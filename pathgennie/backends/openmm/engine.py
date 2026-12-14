"""OpenMM in-process engine adapter for the PathGennie core driver.

Wraps one or more ``openmm.Context`` objects — all sharing a single ``System``,
on one GPU or several — behind the :class:`pathgennie.core.engine.Engine`
protocol so the shared :class:`~pathgennie.core.driver.PathGennieDriver` can run
the OpenMM backend and *saturate the cards it is given*.

GPU saturation, on one card or several
--------------------------------------
Path generation is lightweight, so the OpenMM backend keeps each GPU busy by
running several swarm walkers concurrently on it. Each concurrent walker needs its own ``Context`` (a Context is not
thread-safe), but every Context is built from the *same* ``System``, and an
OpenMM ``State`` snapshot is portable across Contexts of the same System. So the
engine keeps:

* a pool of ``n_workers`` Contexts per device, handed out one-per-thread
  through a thread-safe queue (OpenMM releases the GIL during ``step()``, so the
  threads genuinely overlap on the GPU); and
* a single immutable-``State`` cache (handles are ints into it), guarded by a
  lock, so any Context can ``setState`` any snapshot.

``n_workers`` can be sized adaptively (``resolve_worker_count`` + a
free-GPU-memory check while the pool is built): grow until either the core count
or the GPU memory budget is reached. With ``n_workers=1`` the engine is exactly
the original single-Context adapter — no extra Contexts are built.

Several GPUs (``devices=[0, 1, ...]``): the engine builds one pool per device
(``n_workers`` Contexts each, pinned with the platform's device-index property;
indices are logical, within ``CUDA_VISIBLE_DEVICES``), and ``run_segment`` takes
its Context from the pool of the ``device`` the executor assigned. Because a
``State`` is a host-side snapshot, a segment may run on any card regardless of
where its input State was produced, so the driver and its selection logic are
unchanged. The primary Simulation Context joins the pool of the device it was
created on, if that device is listed.

A *handle* is an integer id into the State cache. ``setState``/``getState``
round-trip positions, velocities **and periodic box vectors**.

Reproducibility note: the driver's selection draws and per-segment velocity
randomisation are seeded, so with a deterministic integrator (e.g. Verlet) a run
is reproducible regardless of which pooled Context executes a segment (the State
fully determines it).

A *stochastic* integrator needs more care. Its RNG stream is created together with
the Context, and OpenMM offers no way to re-seed it afterwards:
``integrator.setRandomNumberSeed()`` on a live Context has no effect, and
``Context.reinitialize(preserveState=True)`` restores the stream from the checkpoint
(and costs ~0.3 s on CUDA, which made seeded runs ~10x slower than unseeded ones).
The engine therefore never rebuilds or reinitialises a Context per segment. Instead
every trial's *velocities* are drawn from the trial's seed
(``setVelocitiesToTemperature(T, seed)``), and, with ``reproducible=True``, every
*cloned* pool Context gets a deterministic thermostat seed at construction, derived
by :func:`derive_context_seed` (a ``SeedSequence`` of ``(seed, index)``, so replicas
with consecutive master seeds do not share thermostat streams). With
``reproducible=True`` but no ``seed`` the clones are seeded randomly (0). The thermostat noise of a trial is then a function of which pooled
Context ran it and of that Context's history, so it is exactly reproducible only
with a single worker; the primary Simulation Context keeps whatever seed its
integrator was built with (the CLI seeds it with ``derive_context_seed(seed, 0)`` when
building the Simulation). Deterministic integrators (Verlet) are fully
reproducible regardless.
"""

from __future__ import annotations

import os
import queue
import subprocess
import threading
from typing import Dict, List, Optional, Sequence

import numpy as np
# --- optional-backend guard -------------------------------------------------
# OpenMM is an optional extra as of this release: it is a large conda-forge
# package and AMBER/GROMACS-only users were forced to install it. This check runs
# BEFORE the real openmm imports below so the failure names the install command
# instead of surfacing a bare "No module named 'openmm'". The CLI dispatches this
# module lazily, so only `pathgennie openmm` is affected.
try:
    import openmm as _openmm_check  # noqa: F401
except ImportError as _exc:  # pragma: no cover - exercised via the guard test
    raise ImportError(
        "The OpenMM backend requires the 'openmm' package, which is no longer a "
        "core PathGennie dependency.\n"
        "Install it with:  pip install 'pathgennie[openmm]'\n"
        "             or:  conda install -c conda-forge openmm\n"
        f"Underlying import error: {_exc}"
    ) from _exc
# ---------------------------------------------------------------------------
from openmm import Context, State, Vec3, XmlSerializer, unit
from openmm.app import Simulation

from pathgennie.core.engine import Handle

NM_TO_ANG = 10.0

__all__ = ["OpenMMEngine", "resolve_worker_count"]


# --------------------------------------------------------------------------- #
# Adaptive worker-count helpers
# --------------------------------------------------------------------------- #
def _cpu_worker_cap() -> int:
    """Upper bound on concurrent workers from the scheduler's core allocation."""
    for var in ("SLURM_CPUS_PER_TASK", "NCPUS"):
        v = os.environ.get(var)
        if v and v.strip().isdigit() and int(v) > 0:
            return int(v)
    return os.cpu_count() or 1


def _gpu_free_total_bytes(device: Optional[int] = None):
    """Return ``(free, total)`` GPU memory in bytes, or ``None`` if unknown.

    Tries torch, then pynvml, then ``nvidia-smi``. ``device`` is a logical index
    interpreted within the current ``CUDA_VISIBLE_DEVICES`` mask (each probe uses
    the same numbering the process sees).
    """
    idx = 0 if device is None else int(device)
    try:  # torch respects CUDA_VISIBLE_DEVICES numbering
        import torch

        if torch.cuda.is_available():
            probe = idx if idx < torch.cuda.device_count() else 0
            free, total = torch.cuda.mem_get_info(probe)
            return int(free), int(total)
    except Exception:  # noqa: BLE001 - best-effort probe
        pass
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return int(mem.free), int(mem.total)
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # noqa: BLE001
        pass
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free,memory.total",
             "--format=csv,noheader,nounits", "-i", str(idx)],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip().splitlines()
        if out:
            free_mb, total_mb = (int(x.strip()) for x in out[0].split(","))
            return free_mb * 1024 * 1024, total_mb * 1024 * 1024
    except Exception:  # noqa: BLE001
        pass
    return None


def resolve_worker_count(requested, device: Optional[int] = None) -> int:
    """Upper bound on concurrent OpenMM Contexts to *attempt* to build.

    ``"auto"`` → the CPU-core cap; an int → that many; ``None``/≤1 → 1. The engine
    further caps this by free GPU memory while it builds the pool, so ``"auto"``
    is safe even on a busy card.
    """
    if isinstance(requested, str):
        if requested.strip().lower() == "auto":
            return max(1, _cpu_worker_cap())
        requested = int(requested)
    if requested is None:
        return 1
    return max(1, int(requested))


def derive_context_seed(seed: int, index: int) -> int:
    """Deterministic OpenMM integrator seed for Context ``index`` (0 = primary).

    Uses ``SeedSequence([seed, index])`` so consecutive master seeds give
    unrelated streams (``seed + index`` would make seed s / clone 1 collide with
    seed s+1 / the primary). Result is in ``[1, 2**31 - 2]`` (0 means "random").
    """
    state = np.random.SeedSequence([int(seed) & 0xFFFFFFFF, int(index)]).generate_state(1)[0]
    return int(state) % (2**31 - 1) or 1


class OpenMMEngine:
    def __init__(
        self,
        simulation: Simulation,
        temperature: float,
        *,
        n_workers=1,
        device: Optional[int] = None,
        devices: Optional[Sequence[int]] = None,
        mem_safety: float = 0.15,
        verbose: bool = False,
        reproducible: bool = False,
        seed: Optional[int] = None,
    ):
        """``n_workers`` is per device. ``devices`` (two or more logical GPU indices)
        enables one Context pool per device; otherwise ``device`` names the single
        card (``None``: wherever the Simulation's Context lives)."""
        self.sim = simulation
        # Seeds the thermostat of each *cloned* Context once, at construction (see
        # the module docstring). Never triggers a per-segment Context rebuild.
        self.reproducible = bool(reproducible)
        self.noise_seed = seed
        self._clone_counter = 0  # global across all device pools -> distinct clone seeds
        self.temperature = temperature * unit.kelvin  # type: ignore
        self._cache: Dict[int, State] = {}
        self._next_id = 0
        self._lock = threading.Lock()
        # Total MD steps run through run_segment and run_until (= force evaluations,
        # one per step).
        self.steps_run = 0
        # Context global parameters (e.g. a bias strength) applied before every
        # segment; see set_global_parameters.
        self._global_params: Dict[str, float] = {}

        devs = [int(d) for d in devices] if devices else []
        if len(set(devs)) != len(devs):
            raise ValueError(f"devices must be distinct, got {list(devices)}")
        if len(devs) <= 1:
            # Single device. Context 0 is the passed Simulation's own Context;
            # extras are clones of the same System on the same card.
            device = devs[0] if devs else device
            cap = resolve_worker_count(n_workers, device)
            self._contexts: List[Context] = [simulation.context]
            self._build_pool(cap, mem_safety, device, verbose)
            self.devices: List[Optional[int]] = [device]
            self._device_contexts: Dict[Optional[int], List[Context]] = {device: self._contexts}
        else:
            # One pool per device, each pinned explicitly. The Simulation's own
            # Context joins the pool of the device it lives on, if listed.
            home = self._context_device(simulation.context)
            self.devices = devs
            self._device_contexts = {}
            for d in devs:
                cap = resolve_worker_count(n_workers, d)
                self._contexts = [simulation.context] if home == d else []
                self._build_pool(cap, mem_safety, d, verbose, pin=True)
                if not self._contexts:
                    raise RuntimeError(f"OpenMMEngine: could not build a Context on device {d}")
                self._device_contexts[d] = self._contexts
            self._contexts = [c for d in devs for c in self._device_contexts[d]]
        self.n_workers = len(self._contexts)
        self.workers_by_device = {d: len(c) for d, c in self._device_contexts.items()}

        self._pools: Dict[Optional[int], "queue.Queue[Context]"] = {}
        for d, ctxs in self._device_contexts.items():
            q: "queue.Queue[Context]" = queue.Queue()
            for ctx in ctxs:
                q.put(ctx)
            self._pools[d] = q
        self._pool = self._pools[self.devices[0]]
        if verbose and len(self.devices) > 1:
            print("OpenMMEngine: Contexts per device " + ", ".join(
                f"{d}: {n}" for d, n in self.workers_by_device.items()))

    # -- pool construction ---------------------------------------------------
    @staticmethod
    def _device_key(platform) -> Optional[str]:
        return {"CUDA": "DeviceIndex", "OpenCL": "OpenCLDeviceIndex"}.get(platform.getName())

    def _context_device(self, ctx: Context) -> Optional[int]:
        """Logical device index a Context runs on (``None`` on CPU/Reference)."""
        platform = ctx.getPlatform()
        key = self._device_key(platform)
        if key is None:
            return None
        try:
            idx = platform.getPropertyValue(ctx, key)
            return int(str(idx).split(",")[0]) if idx not in (None, "") else None
        except Exception:  # noqa: BLE001 - properties are best-effort
            return None

    def _clone_context(self, device: Optional[int] = None) -> Context:
        """A new Context of the same System; on ``device`` if given, else on the
        primary Context's device. On CPU/Reference ``device`` is only a label."""
        # A Context owns its integrator, so each clone needs a fresh copy.
        integrator = XmlSerializer.deserialize(XmlSerializer.serialize(self.sim.integrator))
        if hasattr(integrator, "setRandomNumberSeed"):
            self._clone_counter += 1
            seed = 0  # 0 = OpenMM picks a fresh random seed per clone
            if self.reproducible and self.noise_seed is not None:
                # index 0 is the primary Context; clones are 1, 2, ... (global counter)
                seed = derive_context_seed(self.noise_seed, self._clone_counter)
            integrator.setRandomNumberSeed(seed)
        platform = self.sim.context.getPlatform()
        props = {}
        key = self._device_key(platform)
        if key is not None and device is not None:
            props[key] = str(int(device))
        elif key is not None:
            try:  # pin extras to the same physical device as the primary Context
                idx = platform.getPropertyValue(self.sim.context, key)
                if idx not in (None, ""):
                    props[key] = idx
            except Exception:  # noqa: BLE001 - properties are best-effort
                props = {}
        if key == "CUDA" and props:
            try:  # keep the primary Context's precision on every card
                props["Precision"] = platform.getPropertyValue(self.sim.context, "Precision")
            except Exception:  # noqa: BLE001
                pass
        if props:
            return Context(self.sim.system, integrator, platform, props)
        return Context(self.sim.system, integrator, platform)

    def _build_pool(self, cap: int, mem_safety: float, device: Optional[int], verbose: bool,
                    pin: bool = False) -> None:
        """Grow ``self._contexts`` to ``cap`` (memory permitting); ``pin`` builds
        the extras explicitly on ``device`` rather than beside the primary Context."""
        while len(self._contexts) < cap:
            free_total = _gpu_free_total_bytes(device)
            if free_total is not None and free_total[0] < mem_safety * free_total[1]:
                break  # memory-limited: stop growing the pool
            try:
                self._contexts.append(self._clone_context(device if pin else None))
            except Exception as exc:  # noqa: BLE001 - fall back to what we have
                if verbose:
                    print(f"OpenMMEngine: stopped context pool at {len(self._contexts)} ({exc})")
                break
        if verbose:
            where = "the GPU" if device is None else f"device {device}"
            print(f"OpenMMEngine: {len(self._contexts)} concurrent context(s) on {where}")

    # -- cache helpers (thread-safe) -----------------------------------------
    def _store(self, state: State) -> int:
        with self._lock:
            handle = self._next_id
            self._next_id += 1
            self._cache[handle] = state
        return handle

    def create_state(self, positions, box_vectors=None) -> int:
        """Initialise the cache from positions (and optional box); return a handle.

        Called once before the concurrent loop, so it uses the primary Context.
        """
        ctx = self.sim.context
        ctx.setPositions(positions)
        if box_vectors is not None:
            ctx.setPeriodicBoxVectors(*box_vectors)
        ctx.setVelocitiesToTemperature(self.temperature)
        return self._store(ctx.getState(getPositions=True, getVelocities=True))

    def clone_anchor(self, handle: Handle) -> Handle:
        # State is immutable; sharing the snapshot is safe.
        assert isinstance(handle, int)
        with self._lock:
            state = self._cache[handle]
        return self._store(state)

    def _prepare_context(self, ctx: Context, state: State, seed: int,
                         randomize_velocities: bool):
        """Load ``state`` into a pooled Context, apply pending global parameters and
        (optionally) redraw velocities. Returns the integrator.

        The Context and its thermostat RNG are reused, never reseeded or rebuilt
        here: each Context is seeded once, at construction (see the module
        docstring). Per-trial randomness comes from the seeded velocity draw only.
        """
        ctx.setState(state)
        integrator = ctx.getIntegrator()
        with self._lock:
            params = dict(self._global_params)
        for name, value in params.items():
            ctx.setParameter(name, float(value))
        if randomize_velocities:
            ctx.setVelocitiesToTemperature(self.temperature, int(seed))
        return integrator

    def set_global_parameters(self, **params: float) -> None:
        """Set Context global parameters (e.g. the strength of a bias force) for all
        subsequent ``run_segment`` / ``run_until`` calls.

        Values are stored under the engine lock and applied with
        ``ctx.setParameter`` to whichever pooled Context runs the next segment, so
        the call is safe while segments are in flight (they keep the values they
        started with). The corresponding ``addGlobalParameter`` must already exist
        on a Force of the System *before* the engine (and its Context pool) is built.
        """
        with self._lock:
            for name, value in params.items():
                self._global_params[str(name)] = float(value)

    def run_until(
        self,
        handle: Handle,
        max_steps: int,
        stop_fn,
        *,
        check_every: int = 10,
        randomize_velocities: bool = False,
        seed: int,
        device: Optional[int] = None,
        save_subframes: bool = False,
        subframe_stride: Optional[int] = None,
    ) -> "tuple[Handle, int, bool, Optional[np.ndarray]]":
        """Propagate ``handle`` in chunks of ``check_every`` steps until
        ``stop_fn(coords)`` fires or ``max_steps`` is reached.

        ``stop_fn`` receives the chunk-end positions as an ``(n_atoms, 3)`` array in
        Å and returns a truthy value to stop. It is evaluated after each chunk (not
        at step 0). Returns ``(new_handle, steps_run, stopped, subframes)``: the
        handle holds the State (positions and velocities) at the chunk where the
        check fired (or at ``max_steps``), ``steps_run`` is a multiple of
        ``check_every`` unless ``max_steps`` cut the last chunk short, and
        ``subframes`` is ``None`` unless ``save_subframes`` (then the Å positions
        after every ``subframe_stride`` steps, default ``check_every``, plus the
        final state). Pooling, seeding and pending global parameters are exactly as
        in :meth:`run_segment`.
        """
        assert isinstance(handle, int)
        check_every = max(1, int(check_every))
        stride = check_every if subframe_stride is None else max(1, int(subframe_stride))
        max_steps = int(max_steps)
        with self._lock:
            state = self._cache[handle]
        pool = self._pools.get(device, self._pool)
        ctx = pool.get()
        done = 0
        try:
            integrator = self._prepare_context(ctx, state, seed, randomize_velocities)
            stopped = False
            subframes: list[np.ndarray] = []
            since_frame = 0
            while done < max_steps:
                chunk = min(check_every, max_steps - done)
                integrator.step(chunk)
                done += chunk
                since_frame += chunk
                pos = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
                coords = np.asarray(pos, dtype=float) * NM_TO_ANG
                stopped = bool(stop_fn(coords))
                if save_subframes and (since_frame >= stride or stopped or done >= max_steps):
                    subframes.append(coords.astype(np.float32))
                    since_frame = 0
                if stopped:
                    break
            new_state = ctx.getState(getPositions=True, getVelocities=True)
        finally:
            pool.put(ctx)
            with self._lock:
                self.steps_run += int(done)
        return self._store(new_state), done, stopped, (np.array(subframes, dtype=np.float32) if save_subframes else None)

    def run_segment(
        self,
        handle: Handle,
        n_steps: int,
        *,
        randomize_velocities: bool,
        seed: int,
        device: Optional[int] = None,
        save_subframes: bool = False,
        subframe_stride: int = 1,
    ) -> "Handle | tuple[Handle, np.ndarray]":
        assert isinstance(handle, int)
        with self._lock:
            state = self._cache[handle]
            self.steps_run += int(n_steps)
        pool = self._pools.get(device, self._pool)
        ctx = pool.get()
        try:
            integrator = self._prepare_context(ctx, state, seed, randomize_velocities)

            if save_subframes:
                subframes: list[np.ndarray] = []
                remaining = int(n_steps)
                while remaining > 0:
                    chunk = min(subframe_stride, remaining)
                    integrator.step(chunk)
                    remaining -= chunk
                    snap = ctx.getState(getPositions=True)
                    pos = snap.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
                    subframes.append(np.asarray(pos, dtype=float) * NM_TO_ANG)
                new_state = ctx.getState(getPositions=True, getVelocities=True)
            else:
                integrator.step(int(n_steps))
                new_state = ctx.getState(getPositions=True, getVelocities=True)
        finally:
            pool.put(ctx)

        result_handle = self._store(new_state)
        if save_subframes:
            return result_handle, np.array(subframes, dtype=np.float32)
        return result_handle

    def get_coords(self, handle: Handle) -> np.ndarray:
        assert isinstance(handle, int)
        with self._lock:
            state = self._cache[handle]
        pos = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)  # type: ignore
        coords = np.asarray(pos, dtype=float) * NM_TO_ANG
        if not np.all(np.isfinite(coords)):
            raise ValueError("OpenMM segment produced non-finite coordinates (unstable dynamics?)")
        return coords

    def get_box(self, handle: Handle) -> Optional[np.ndarray]:
        """Box vectors of ``handle`` as a ``(3, 3)`` array of rows in Å, or ``None``
        for a non-periodic System. Under a barostat each State has its own box."""
        if not self.sim.system.usesPeriodicBoundaryConditions():
            return None
        assert isinstance(handle, int)
        with self._lock:
            state = self._cache[handle]
        vecs = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)  # type: ignore
        return np.asarray(vecs, dtype=float) * NM_TO_ANG

    def release(self, handle: Handle) -> None:
        assert isinstance(handle, int)
        with self._lock:
            self._cache.pop(handle, None)

    def create_handle(self, coords: np.ndarray, box: Optional[np.ndarray] = None) -> int:
        """Re-create a handle from an ``(n_atoms, 3)`` coordinate array (Å).

        Used by checkpoint restart. Uses the primary context to build a State
        with fresh Maxwell–Boltzmann velocities. ``box`` (``(3, 3)`` rows in Å)
        restores the frame's own box; without it the State keeps whatever box the
        primary context has (the starting box), which is wrong under a barostat.
        """
        positions = (np.asarray(coords, dtype=float) / NM_TO_ANG) * unit.nanometers
        ctx = self.sim.context
        if box is not None:
            b = np.asarray(box, dtype=float).reshape(3, 3) / NM_TO_ANG
            ctx.setPeriodicBoxVectors(*[Vec3(*row) * unit.nanometer for row in b])
        ctx.setPositions(positions)
        ctx.setVelocitiesToTemperature(self.temperature)
        return self._store(ctx.getState(getPositions=True, getVelocities=True))

    # -- restart files (PG-022) ---------------------------------------------
    def write_restart(self, handle: Handle, path) -> None:
        """Write the stored State (positions, velocities, box) as an OpenMM XML file.

        Atomic (temp file + rename) so a kill mid-write cannot corrupt an earlier
        restart file. Round-trips exactly through :meth:`load_state`.
        """
        import os
        from pathlib import Path

        from openmm import XmlSerializer

        assert isinstance(handle, int)
        with self._lock:
            state = self._cache[handle]
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(XmlSerializer.serialize(state), encoding="utf-8")
        os.replace(tmp, path)

    def load_state(self, path) -> int:
        """Load an XML State written by :meth:`write_restart`; return a handle.

        Positions, velocities and box are restored as written (no velocity
        re-draw). Raises ``ValueError`` if the atom count does not match the System.
        """
        from pathlib import Path

        from openmm import XmlSerializer

        state = XmlSerializer.deserialize(Path(path).read_text(encoding="utf-8"))
        n = self.sim.system.getNumParticles()
        if state.getPositions().__len__() != n:
            raise ValueError(
                f"restart state {path} has {len(state.getPositions())} atoms, "
                f"but the System has {n}")
        return self._store(state)
