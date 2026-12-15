"""Backend-independent PathGennie adaptive-sampling driver.

This is the single implementation of the cycle that the OpenMM, AMBER and
GROMACS backends previously each carried their own copy of:

    for cycle in range(max_cycle):
        run N samplers (tau1) from the anchor with fresh velocities   # swarm
        score each by progress in CV space and softmax-select one     # selection
        extend the chosen sampler for tau2 (runner)                   # commit
        update the anchor, optionally rejecting a worse candidate
        check convergence

The swarm is evaluated through a :class:`ParallelExecutor`, so spreading the
``N`` trials across multiple GPUs is a matter of passing a device pool — the
selection/anchor logic here is untouched by the degree of parallelism.

Two trial schemes (``scheme``):

``parallel`` (default, the scheme above)
    ``N`` samplers per cycle, one drawn by softmax over their metrics
    (``selection="softmax"``). With ``selection="first_accept"`` the samplers are
    taken in index order and the first that beats the anchor is extended; if none
    of ``max_trial`` does, one unbiased ``tau1 + tau2`` segment from the anchor is
    the candidate (the rule of the PathGennie papers). It differs from the serial
    scheme below in its fallback, in drawing all seeds up front and in logging to
    ``trial_log``; the two were developed on separate branches and are both kept.
``serial`` (probe until accepted; the original PathGennie 0.0.0 scheme)
    samplers are run one after another from the anchor, each with fresh
    velocities, until one beats the acceptance threshold; that one is committed.
    The threshold is the *record* -- the highest committed metric so far
    (``accept="record"``, as in 0.0.0) -- or the current anchor metric
    (``accept="anchor"``). There is no softmax and no ``sigma``; the number of
    probes a cycle needs is geometric with the per-probe success probability,
    so it is itself an observable. After ``max_try`` probes without success the
    cycle is *censored* and either the best probe is committed
    (``on_max_try="best"``) or the anchor is kept (``"stay"``).

    Probes from one anchor are independent, so ``batch_size`` of them may run
    concurrently: the accepted probe is the first success *in index order*,
    which has exactly the statistics of a one-at-a-time loop. Probes of the
    batch that come after it are wasted compute but are still logged (flagged
    ``after_accept``). ``batch_size=1`` is strictly sequential.

A :class:`~pathgennie.core.cyclelog.CycleLogger` (``cycle_logger``) streams one
row per cycle and one per evaluated trial while the run proceeds.

Correctness fixes relative to the original backends:

* a single master RNG (``seed``) drives both per-segment seeds and the selection
  draw, so a run is reproducible;
* the final frame is always saved -- converged, ``max_cycle`` reached, or the run
  interrupted (it used to be skipped when ``cycle % save_freq != 0``) -- and the
  final anchor state is written to a restart file when the engine supports it
  (``engine.write_restart``);
* frames and metrics are flushed to disk via ``flush_fn`` every ``flush_freq`` cycles
  *or* every ``flush_interval_s`` seconds, whichever comes first (either may be 0 to
  disable that trigger), so a run killed at walltime leaves its output behind; ``request_stop()`` ends a run cleanly at a cycle boundary;
* trial handles are released each cycle so scratch usage stays bounded.
"""

from __future__ import annotations

import json
import os
import threading
import time
import warnings
from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np

from .box import FrameCoords, call_with_box, create_handle, frame_coords
from .engine import Engine, Handle
from .memory import SelectionMemory
from .parallel import ParallelExecutor, SerialExecutor
from .progress import ProgressVariable
from .selection import selection_probs

__all__ = ["PathGennieDriver", "TrialResult", "scheme_options", "selection_options", "output_options"]


def scheme_options(pg_cfg: dict) -> dict:
    """Driver keyword arguments for the trial scheme, from the ``pathgennie:`` block.

    ::

        scheme: serial            # parallel (default) | serial
        serial:
          accept: record          # record (beat the best committed metric so far) | anchor
          max_try: 1000           # probes per cycle before the cycle is censored
          batch_size: auto        # probes run concurrently (auto = executor workers; 1 = one at a time)
          on_max_try: best        # best (commit the best probe) | stay (keep the anchor)
          min_gain: 0.0           # accept only if metric > threshold + min_gain
    """

    scheme = pg_cfg.get("scheme") or "parallel"
    opts = {"scheme": scheme}
    if scheme == "serial":
        ser = dict(pg_cfg.get("serial") or {})
        unknown = set(ser) - {"accept", "max_try", "batch_size", "on_max_try", "min_gain"}
        if unknown:
            raise ValueError(f"unknown pathgennie.serial option(s): {sorted(unknown)}")
        opts.update(
            accept=ser.get("accept", "record"),
            max_try=int(ser.get("max_try", 1000)),
            batch_size=ser.get("batch_size", "auto"),
            on_max_try=ser.get("on_max_try", "best"),
            min_gain=float(ser.get("min_gain", 0.0)),
        )
    return opts


def selection_options(pg_cfg: dict) -> dict:
    """Driver keyword arguments for the selection rule of the parallel scheme, from the ``pathgennie:`` block.

    ::

        selection: first_accept     # softmax (default) | first_accept
        accept_batch: 12            # first_accept: samplers run at a time (0 = all max_trial)
        runner_velocities: continue # continue (default) | fresh
        trial_log: trials.jsonl     # one JSON line per cycle (appended to)
    """
    return dict(selection=pg_cfg.get("selection") or "softmax", accept_batch=int(pg_cfg.get("accept_batch") or 0),
                runner_velocities=pg_cfg.get("runner_velocities") or "continue", trial_log=pg_cfg.get("trial_log"))


def output_options(pg_cfg: dict, restart_path=None, flush_fn=None, stop_event=None) -> dict:
    """Driver keyword arguments for output durability, from the ``pathgennie:`` block.

    ::

        save_at: start       # start: frames at cycles 0, N, 2N, ... | end: N-1, 2N-1, ... | final: final frame only
                             # (the final frame is always saved too, without duplicating a saved one)
        flush_freq: 100      # flush every N completed cycles (default 100; 0 = no cycle trigger)
        flush_interval_s: 900  # ...or when this many seconds passed since the last flush (default 900; 0 = no time trigger)

    A flush rewrites all frames (O(frames)); for very large trajectories raise both,
    or set both to 0 to flush only on interruption / at the end.
    """

    save_at = pg_cfg.get("save_at") or "start"
    opts = {"save_at": save_at, "restart_path": restart_path, "flush_fn": flush_fn,
            "stop_event": stop_event}
    if pg_cfg.get("flush_freq") is not None:
        opts["flush_freq"] = int(pg_cfg["flush_freq"])
    if pg_cfg.get("flush_interval_s") is not None:
        opts["flush_interval_s"] = float(pg_cfg["flush_interval_s"])
    return opts


def check_restart_from(restart_from, restart_path) -> None:
    """Refuse a ``restart_from`` file that this run would overwrite as its own restart
    output: the run would replace its starting state while it is being read, and a
    crash would leave no copy of the state it started from."""
    if restart_from is None or restart_path is None:
        return
    from pathlib import Path

    if Path(restart_from).resolve() == Path(restart_path).resolve():
        raise ValueError(
            f"pathgennie.restart_from ({restart_from}) is the same file as this run's restart "
            f"output ({restart_path}); copy it elsewhere or set output.restart to a different name")


@dataclass
class TrialResult:
    handle: Handle
    cv: np.ndarray
    metric: float
    coords: np.ndarray
    device: Optional[int] = None
    index: int = -1   # position in this cycle's seed list (for subframe replay)


class PathGennieDriver:
    def __init__(
        self,
        engine: Engine,
        progress: ProgressVariable,
        convergence_fn: Callable[[np.ndarray], bool],
        *,
        executor: Optional[ParallelExecutor] = None,
        sigma: float = 0.1,
        seed: Optional[int] = None,
        reject_worse_tau2: bool = False,
        reject_worse_anchor: bool = False,
        verbosity: int = 1,
        save_subframes: bool = False,
        subframe_stride: int = 1,
        checkpoint_freq: int = 0,
        scheme: str = "parallel",
        accept: str = "record",
        max_try: int = 1000,
        batch_size: Optional[int] = None,
        on_max_try: str = "best",
        min_gain: float = 0.0,
        cycle_logger=None,
        save_at: str = "start",
        flush_freq: Optional[int] = None,
        flush_fn: Optional[Callable[[np.ndarray, np.ndarray], None]] = None,
        restart_path: Optional[str] = None,
        flush_interval_s: float = 900.0,
        stop_event: Optional[threading.Event] = None,
        selection: str = "softmax",
        accept_batch: int = 0,
        trial_log: Optional[str] = None,
        memory: Optional[SelectionMemory] = None,
        runner_velocities: str = "continue",
    ):
        # selection="first_accept" is the rule the PathGennie papers describe (JCTC 2025; JCTC 2026 §2.1): samplers
        # are drawn in order and the first that advances the metric beyond the anchor's is accepted and extended by
        # tau2; if none of max_trial does, an unbiased tau1+tau2 fallback from the anchor becomes the candidate.
        # Samplers run in parallel batches of accept_batch (0 = all max_trial at once); within a batch the
        # lowest-index advancing sampler wins, so the outcome is the sequential rule's, and every sampler run in a
        # batch is counted as spent. Added 25 Oct 2026 for the protocol ablation (phase1/ablation_F_MeCl.md).
        if selection not in ("softmax", "first_accept"):
            raise ValueError(f"selection must be 'softmax' or 'first_accept', not {selection!r}")
        if scheme == "serial" and selection != "softmax":
            raise ValueError("selection='first_accept' belongs to scheme='parallel'; scheme='serial' has its own rule")
        if scheme == "serial" and memory is not None:
            raise ValueError("memory is supported with scheme='parallel' only")
        if save_at not in ("start", "end", "final"):
            raise ValueError(f"save_at must be 'start', 'end' or 'final', not {save_at!r}")
        if scheme not in ("parallel", "serial"):
            raise ValueError(f"scheme must be 'parallel' or 'serial', not {scheme!r}")
        if accept not in ("record", "anchor"):
            raise ValueError(f"accept must be 'record' or 'anchor', not {accept!r}")
        if on_max_try not in ("best", "stay"):
            raise ValueError(f"on_max_try must be 'best' or 'stay', not {on_max_try!r}")
        if int(max_try) < 1:
            raise ValueError("max_try must be >= 1")
        self.engine = engine
        self.progress = progress
        self.convergence_fn = convergence_fn
        self.executor = executor or SerialExecutor()
        self.sigma = float(sigma)
        self.rng = np.random.default_rng(seed)
        self.reject_worse_tau2 = bool(reject_worse_tau2)
        self.reject_worse_anchor = bool(reject_worse_anchor)
        self.verbosity = int(verbosity)
        self.save_subframes = bool(save_subframes)
        self.subframe_stride = max(1, int(subframe_stride))
        self.checkpoint_freq = max(0, int(checkpoint_freq))
        self.scheme = scheme
        self.accept = accept
        self.max_try = int(max_try)
        if batch_size in (None, "auto"):
            batch_size = getattr(self.executor, "_max_workers", 1)
        self.batch_size = max(1, int(batch_size))
        self.on_max_try = on_max_try
        self.min_gain = float(min_gain)
        self.cycle_logger = cycle_logger
        # Output durability (PG-021/PG-022). ``save_at`` places the periodic
        # frames: 'start' = cycles 0, N, 2N, ... (cycle % N == 0); 'end' = the end
        # of each block of N cycles (cycle + 1) % N == 0, i.e. N-1, 2N-1, ...;
        # 'final' = no periodic frames. The final frame is always written, unless
        # already saved. ``flush_fn(frames, metrics)`` (and the O(1)
        # restart file) is called at cycle boundaries after every ``flush_freq``
        # completed cycles (default 100; 0 = off) *or* once ``flush_interval_s``
        # seconds (default 900; 0 = off) have passed since the last flush,
        # whichever comes first, and when the run is interrupted. Each flush
        # rewrites all frames (O(frames)). ``restart_path`` receives the final anchor
        # state (positions, velocities, box) via ``engine.write_restart`` when the
        # engine provides it.
        self.save_at = save_at
        self.flush_freq = None if flush_freq is None else max(0, int(flush_freq))
        self.flush_interval_s = max(0.0, float(flush_interval_s))
        self.flush_fn = flush_fn
        self.restart_path = None if restart_path is None else str(restart_path)
        # Clean-stop flag, checked at the cycle boundary. The driver installs no
        # signal handlers; see pathgennie.core.stopsignal for the CLI opt-in.
        self._stop_event = stop_event if stop_event is not None else threading.Event()
        self.stopped_early = False
        self.selection = selection
        self.accept_batch = max(0, int(accept_batch))
        # trial_log: path of a JSON-lines file, one line per cycle with the metric of every sampler run, which
        # one was taken, and the metric after tau2. It gives acceptance, gain and the gain kept after relaxation
        # per cycle (phaseX/TUNING_STRATEGY.md, 18 Nov 2026). Appended to, so a resumed run continues the file.
        # (cycle_logger is the newer, richer log; trial_log is kept for the existing analysis scripts.) With
        # scheme="serial" only the kept probes (the accepted one and the best) are listed in "trial_metrics",
        # while "n_tried" counts every probe; "chosen" always indexes "trial_metrics".
        self.trial_log = str(trial_log) if trial_log else None
        # memory: optional SelectionMemory (core/memory.py, 28 Nov 2026). The softmax metric of a trial becomes
        # metric - weight * ln(1 + n), n = committed anchors in the trial end's cell; the start and every committed
        # anchor are added. Softmax only: first-accept compares with the anchor's metric, which memory would change.
        if memory is not None and selection != "softmax":
            raise ValueError("memory is supported with selection='softmax' only")
        self.memory = memory
        # runner_velocities (29 Nov 2026, phaseX/TS8): "continue" (default, the PathGennie rule) runs the tau2 runner
        # with the chosen sampler's velocities; "fresh" redraws Maxwell-Boltzmann velocities at the sampler's end
        # coordinates, so the selected sampler's momentum is not carried into the commit. Seeds are drawn as before.
        if runner_velocities not in ("continue", "fresh"):
            raise ValueError(f"runner_velocities must be 'continue' or 'fresh', not {runner_velocities!r}")
        self.runner_velocities = runner_velocities

    def request_stop(self) -> None:
        """Ask the run to stop cleanly: the current cycle completes, then the run
        exits through the normal finalize path and returns its results as usual.
        Safe to call from a signal handler or another thread."""
        self._stop_event.set()

    @property
    def stop_requested(self) -> bool:
        return self._stop_event.is_set()

    def _seed(self) -> int:
        return int(self.rng.integers(1, 2_147_483_647))

    def _evaluate(self, coords: np.ndarray, cycle: Optional[int] = None):
        cv = np.asarray(self.progress.project(coords, cycle=cycle), dtype=float)
        return cv, float(self.progress.metric(cv))

    def _restore_memory(self, checkpoint_path, cycle: int, trajectory) -> bool:
        """Restore the selection memory on resume. The counts are in ``<checkpoint>.memory.json``, written with every
        checkpoint. Without a side file of the same cycle they are rebuilt from the saved frames, which is only an
        approximation (the start is missing, frames exist every save_freq cycles only, and subframes count too)."""
        side = f"{checkpoint_path}.memory.json"
        if os.path.exists(side):
            try:
                with open(side) as fh:
                    state = json.load(fh)
            except (OSError, ValueError):                              # unreadable or truncated: rebuild below
                state = {}
            if int(state.get("cycle", -1)) == int(cycle):
                self.memory.load_state(state)                          # raises on another cell or weight
                return True
        for frame in trajectory:
            self.memory.add(frame)
        warnings.warn(
            f"Resuming with a selection memory but without its side file for cycle {cycle} ({side}): the counts were "
            f"rebuilt from the {len(trajectory)} saved frames. They miss the start structure and unsaved cycles, and "
            "count subframes, so the penalties differ from an uninterrupted run.",
            RuntimeWarning, stacklevel=3,
        )
        return True

    def _save_memory(self, checkpoint_path, cycle: int) -> None:
        """Write the memory counts beside the checkpoint (whole file, then renamed: never half a file)."""
        side = f"{checkpoint_path}.memory.json"
        with open(side + ".tmp", "w") as fh:
            json.dump({"cycle": int(cycle), **self.memory.state()}, fh)
        os.replace(side + ".tmp", side)

    def run(
        self,
        initial_handle: Handle,
        *,
        tau1: int,
        tau2: int,
        max_trial: int,
        max_cycle: int,
        save_freq: int = 10,
        collect_seeds: bool = False,
        checkpoint_path: Optional[str] = None,
        checkpoint_freq: Optional[int] = None,
    ):
        """Run the adaptive cycle and return ``(trajectory, metrics)`` arrays.

        ``trajectory`` has shape ``(n_saved, n_atoms, 3)`` in Angstrom;
        ``metrics`` has shape ``(n_cycles,)``.

        When ``collect_seeds`` is True, an independent clone of the committed
        anchor is retained for every saved frame and the call returns
        ``(trajectory, metrics, seed_handles)`` — restartable seeds aligned with
        the trajectory frames, for handing to a downstream sampling stage
        (e.g. Weighted Ensemble). Default behaviour and the 2-tuple return are
        unchanged.
        """
        # tau2 should not exceed tau1. tau1 is the exploratory push across the barrier
        # (fresh velocities, best of max_trial kept); tau2 is the relaxation that follows
        # with velocities continued. Relaxing for longer than you pushed lets the downward
        # fall cancel the progress just made. Checked here rather than per-backend so no
        # YAML config can violate it silently in any of them.
        if int(tau2) > int(tau1):
            warnings.warn(
                f"tau2_steps ({tau2}) exceeds tau1_steps ({tau1}): the relaxation segment is "
                "longer than the exploratory push, which can cancel progress. This was a hard "
                "error; it is a warning while the tau2 scan tests whether the rule holds.",
                RuntimeWarning, stacklevel=2,
            )
        ckpt_freq = self.checkpoint_freq if checkpoint_freq is None else max(0, int(checkpoint_freq))
        start_cycle = 0
        resumed_memory = False

        trajectory: List[np.ndarray] = []
        metric_history: List[float] = []
        seed_handles: List[Handle] = []
        last_saved_cycle = -1

        if checkpoint_path is not None:
            from .storage import HDF5Storage
            ckpt = HDF5Storage.load_checkpoint(checkpoint_path)
            if ckpt is not None:
                start_cycle = ckpt["cycle"] + 1
                self.rng.bit_generator.state = ckpt["rng_state"]
                # The anchor's own box (None for checkpoints written before boxes
                # were stored): under a barostat the starting box would be wrong.
                anchor_coords = FrameCoords(ckpt["anchor_coords"], ckpt.get("anchor_box"))
                anchor_cv = ckpt["anchor_cv"]
                anchor_metric = float(ckpt["anchor_metric"])
                anchor = create_handle(self.engine, anchor_coords)
                if len(ckpt["trajectory"]) > 0:
                    trajectory = list(ckpt["trajectory"])
                if len(ckpt["metric_history"]) > 0:
                    metric_history = list(ckpt["metric_history"])
                if self.memory is not None:
                    resumed_memory = self._restore_memory(checkpoint_path, ckpt["cycle"], trajectory)
                if self.verbosity:
                    print(f"Resuming from checkpoint at cycle {start_cycle} (loaded {len(trajectory)} frames)")
            else:
                anchor = initial_handle
                anchor_coords = frame_coords(self.engine, anchor)
                anchor_cv, anchor_metric = self._evaluate(anchor_coords, cycle=0)
            storage = HDF5Storage(checkpoint_path)
        else:
            anchor = initial_handle
            anchor_coords = frame_coords(self.engine, anchor)
            anchor_cv, anchor_metric = self._evaluate(anchor_coords, cycle=0)
            storage = None
        if self.memory is not None and not resumed_memory:
            self.memory.add(anchor_coords)

        # A per-frame "box" dataset, aligned with "trajectory", when the engine
        # reports a box. Subframes have no box of their own; they get NaN rows so
        # the two datasets stay aligned.
        store_box = getattr(anchor_coords, "box", None) is not None

        def save_frame(coords: np.ndarray, handle: Handle, metric_val: float) -> None:
            trajectory.append(coords.copy())
            if collect_seeds:
                seed_handles.append(self.engine.clone_anchor(handle))
            if storage is not None:
                storage.append("trajectory", np.asarray(coords))
                storage.append("metric", np.array([metric_val]))
                if store_box:
                    box = getattr(coords, "box", None)
                    storage.append("box", np.full((3, 3), np.nan) if box is None else box)

        def save_subframe_block(frames: np.ndarray, metric_val: float) -> None:
            for frame in np.asarray(frames):
                trajectory.append(frame.copy())
                if collect_seeds:
                    seed_handles.append(self.engine.create_handle(frame))
                if storage is not None:
                    storage.append("trajectory", frame)
                    storage.append("metric", np.array([metric_val]))
                    if store_box:
                        storage.append("box", np.full((3, 3), np.nan))

        cycle_seeds: List[int] = []

        def worker(trial_index: int, device: Optional[int]) -> Optional[TrialResult]:
            # A swarm exists because short segments are unreliable: integrators go
            # unstable, MD subprocesses get killed, scratch writes fail. Letting one
            # casualty out of `max_trial` propagate would discard every completed
            # cycle of a multi-hour run, so a failed trial is quarantined and the
            # cycle proceeds on the survivors. A cycle in which *nothing* survives
            # is a real failure and is raised below.
            handle = None
            seg = None
            try:
                handle = self.engine.clone_anchor(anchor)
                seg = self.engine.run_segment(
                    handle, tau1, randomize_velocities=True,
                    seed=cycle_seeds[trial_index], device=device,
                )
                coords = frame_coords(self.engine, seg)
                cv, metric = self._evaluate(coords, cycle=cycle)
            except Exception as exc:  # noqa: BLE001 - one trial, not the run
                for stray in (seg, handle):
                    if stray is not None:
                        try:
                            self.engine.release(stray)
                        except Exception:  # noqa: BLE001 - already failing
                            pass
                if self.verbosity:
                    print(f"Cycle {cycle}: trial {trial_index} quarantined "
                          f"({type(exc).__name__}: {exc})")
                return None
            # The cloned anchor was only the *input* to this segment; run_segment
            # returned a fresh handle (seg), so release the clone now. Otherwise
            # one clone (a scratch restart file for AMBER/GROMACS, a cache entry
            # for OpenMM) leaks per trial per cycle and fills scratch on long runs.
            if seg != handle:
                self.engine.release(handle)
            return TrialResult(handle=seg, cv=cv, metric=metric, coords=coords, device=device,
                               index=trial_index)

        def all_failed(n: int) -> RuntimeError:
            return RuntimeError(
                f"all {n} trials failed at cycle {cycle}; the run cannot "
                "continue. Quarantining individual trials is deliberate, but a "
                "wholly failed cycle indicates a systematic problem (bad "
                "topology, missing executable, exhausted scratch) rather than an "
                "unlucky segment."
            )

        def trial_row(t_idx, t, batch=0, prob=np.nan, chosen=False, after=False):
            if t is None:
                return dict(cycle=cycle, trial=t_idx, batch=batch, after_accept=after)
            return dict(cycle=cycle, trial=t_idx, batch=batch, metric=t.metric,
                        above_anchor=t.metric > anchor_metric, above_record=t.metric > record,
                        prob=prob, chosen=chosen, after_accept=after)

        def parallel_swarm():
            """N samplers, softmax selection. Returns (trials, chosen_idx, rows, info)."""
            # Draw all per-trial seeds up front on the main thread so the
            # seed -> trial mapping is deterministic regardless of executor
            # scheduling (numpy's Generator is not thread-safe). This makes a
            # seeded run reproducible under ThreadDevicePool, matching Serial.
            cycle_seeds[:] = [self._seed() for _ in range(max_trial)]
            all_trials = self.executor.map(worker, list(range(max_trial)))
            trials = [t for t in all_trials if t is not None]
            if not trials:
                raise all_failed(max_trial)
            metrics = np.array([t.metric for t in trials], dtype=float)
            penalties = None
            if self.memory is not None:
                penalties = [float(self.memory.penalty(t.coords)) for t in trials]
                metrics = metrics - np.asarray(penalties, dtype=float)
            # Same draw as softmax_select (one rng.choice), so seeded runs are unchanged.
            probs = selection_probs(metrics, self.sigma)
            chosen_idx = int(self.rng.choice(probs.size, p=probs))
            prob_of = {t.index: p for t, p in zip(trials, probs)}
            rows = [trial_row(i, t, prob=prob_of.get(i, np.nan),
                              chosen=(t is not None and t.index == trials[chosen_idx].index))
                    for i, t in enumerate(all_trials)]
            info = dict(n_trials=max_trial, n_failed=max_trial - len(trials), threshold=np.nan,
                        chosen_prob=float(probs[chosen_idx]), accepted=True, censored=False,
                        fallback=False, penalties=penalties)
            return trials, chosen_idx, rows, info

        def first_accept_swarm():
            """Samplers in index order, in batches of ``accept_batch``; the first that beats the anchor is chosen.

            Returns ``chosen_idx=None`` with ``info["fallback"]=True`` when none of ``max_trial`` advanced: the
            caller then runs the unbiased tau1 + tau2 fallback. Every sampler of a started batch counts as spent.
            """
            cycle_seeds[:] = [self._seed() for _ in range(max_trial)]      # all up front, as in the softmax swarm
            trials, chosen_idx, n_bad, n_tried, rows = [], None, 0, 0, []
            step = self.accept_batch or max_trial
            for b, lo in enumerate(range(0, max_trial, step)):
                idx = list(range(lo, min(lo + step, max_trial)))
                results = self.executor.map(worker, idx)
                n_tried += len(idx)
                for t_idx, t in zip(idx, results):                     # map preserves order: lowest index first
                    after = chosen_idx is not None
                    if t is None:
                        n_bad += 1
                        rows.append(trial_row(t_idx, None, b, after=after))
                        continue
                    trials.append(t)
                    hit = (not after) and t.metric > anchor_metric
                    if hit:
                        chosen_idx = len(trials) - 1
                    rows.append(trial_row(t_idx, t, b, chosen=hit, after=after))
                if chosen_idx is not None:
                    break
            if not trials:
                raise all_failed(n_tried)
            info = dict(n_trials=n_tried, n_failed=n_bad, threshold=anchor_metric, chosen_prob=np.nan,
                        accepted=chosen_idx is not None, censored=False, fallback=chosen_idx is None, penalties=None)
            return trials, chosen_idx, rows, info

        def serial_swarm(threshold: float):
            """Probe until one sampler beats ``threshold`` (first success in index order).

            Only the accepted probe and the best probe so far are kept alive, so
            memory/scratch stays bounded however many probes a cycle needs.
            """
            # One master draw per cycle; probe i's seed is derived from (base, i).
            # The master RNG therefore advances identically whatever batch_size is,
            # so batch_size changes only the speed of a seeded run, not its result.
            cycle_seeds.clear()
            base = self._seed()
            accepted = best = None
            n_eval = n_failed = 0
            rows = []
            batch = 0
            while n_eval < self.max_try and accepted is None:
                m = min(self.batch_size, self.max_try - n_eval)
                start = len(cycle_seeds)
                cycle_seeds.extend(
                    int(np.random.SeedSequence([base, i]).generate_state(1)[0] % 2_147_483_646) + 1
                    for i in range(start, start + m))
                results = self.executor.map(worker, list(range(start, start + m)))
                prev_best = best
                for t_idx, t in zip(range(start, start + m), results):
                    after = accepted is not None
                    if t is None:
                        n_failed += 1
                        rows.append(trial_row(t_idx, None, batch, after=after))
                        continue
                    hit = (not after) and t.metric > threshold + self.min_gain
                    rows.append(trial_row(t_idx, t, batch, chosen=hit, after=after))
                    if hit:
                        accepted = t
                    if best is None or t.metric > best.metric:
                        best = t
                for t in results:
                    if t is not None and t is not accepted and t is not best:
                        self.engine.release(t.handle)
                if prev_best is not None and prev_best is not best and prev_best is not accepted:
                    self.engine.release(prev_best.handle)
                n_eval += m
                batch += 1
            if best is None:
                raise all_failed(n_eval)
            censored = accepted is None
            if censored and self.on_max_try == "best":
                chosen = best
                for r in rows:
                    if r.get("trial") == best.index:
                        r["chosen"] = True
            else:
                chosen = accepted
            trials = [accepted] if accepted is not None else []
            if best is not accepted:
                trials.append(best)
            chosen_idx = None if chosen is None else next(i for i, t in enumerate(trials) if t is chosen)
            info = dict(n_trials=n_eval, n_failed=n_failed, threshold=threshold, chosen_prob=np.nan,
                        accepted=not censored, censored=censored, fallback=False, penalties=None)
            return trials, chosen_idx, rows, info

        eff_flush = 100 if self.flush_freq is None else self.flush_freq

        def warn(what: str, exc: BaseException) -> None:
            print(f"Warning: {what} failed ({type(exc).__name__}: {exc})")

        def write_restart() -> None:
            writer = getattr(self.engine, "write_restart", None)
            if self.restart_path is None or writer is None:
                return
            try:
                writer(anchor, self.restart_path)
            except Exception as exc:  # noqa: BLE001 - best effort, never fails the run
                warn("writing the restart file", exc)

        def flush_outputs() -> None:
            if self.flush_fn is None:
                return
            try:
                self.flush_fn(np.asarray(trajectory), np.asarray(metric_history))
            except Exception as exc:  # noqa: BLE001 - best effort
                warn("flushing frames/metrics", exc)

        def flush() -> None:
            # restart file first (small, most valuable), then metrics + trajectory
            # (the flush_fn writes metrics before the trajectory).
            write_restart()
            flush_outputs()

        def finalize(do_flush: bool) -> None:
            """Keep the final state; every step is separate and best effort.

            Order: restart file, last frame/seed (if not already saved), then (only
            when interrupted -- on the normal path the caller writes the outputs)
            metrics + trajectory. A run cut short by a stop request also writes a
            checkpoint (when HDF5 storage is set) so a resume does not repeat cycles."""
            write_restart()
            if last_cycle_done is not None and last_saved_cycle != last_cycle_done:
                try:
                    save_frame(anchor_coords, anchor, anchor_metric)
                except Exception as exc:  # noqa: BLE001
                    warn("saving the final frame", exc)
            if (self.stopped_early and storage is not None and last_cycle_done is not None
                    and last_ckpt_cycle != last_cycle_done):
                try:
                    storage.save_checkpoint(
                        cycle=last_cycle_done,
                        rng_state=self.rng.bit_generator.state,
                        anchor_coords=np.asarray(anchor_coords),
                        anchor_box=getattr(anchor_coords, "box", None),
                        anchor_cv=anchor_cv,
                        anchor_metric=anchor_metric,
                        metric_history=metric_history,
                    )
                    if self.memory is not None:
                        self._save_memory(checkpoint_path, last_cycle_done)
                except Exception as exc:  # noqa: BLE001
                    warn("writing the final checkpoint", exc)
            if do_flush:
                flush_outputs()

        closed = False

        def close_outputs() -> None:
            """Close the HDF5 checkpoint and the cycle log (each guarded, idempotent)."""
            nonlocal closed
            if closed:
                return
            closed = True
            if storage is not None:
                try:
                    storage.close()
                except Exception as exc:  # noqa: BLE001
                    warn("closing the checkpoint file", exc)
            if self.cycle_logger is not None:
                try:
                    self.cycle_logger.close()
                except Exception as exc:  # noqa: BLE001
                    warn("closing the cycle log", exc)

        # The record is the highest committed metric so far (the serial scheme's
        # default acceptance threshold; also logged for the parallel scheme).
        record = max([anchor_metric] + [float(m) for m in metric_history])
        converged_at: Optional[int] = None
        n_quarantined = 0
        n_censored = 0
        last_cycle_done: Optional[int] = None
        last_flush_t = time.monotonic()
        last_ckpt_cycle: Optional[int] = None
        try:
            for cycle in range(start_cycle, max_cycle):
                if self._stop_event.is_set():
                    # Stop requested (CLI signal handler or request_stop()): the
                    # previous cycle is complete and committed; finish normally.
                    self.stopped_early = True
                    if self.verbosity:
                        print(f"Stop requested: ending before cycle {cycle}")
                    break
                previous_anchor = anchor

                if self.scheme == "parallel" and self.selection == "first_accept":
                    trials, chosen_idx, trial_rows, info = first_accept_swarm()
                elif self.scheme == "parallel":
                    trials, chosen_idx, trial_rows, info = parallel_swarm()
                else:
                    threshold = record if self.accept == "record" else anchor_metric
                    trials, chosen_idx, trial_rows, info = serial_swarm(threshold)
                    n_censored += int(info["censored"])
                n_quarantined += info["n_failed"]
                tau2_metric = np.nan
                fallback = info["fallback"]
                tau2_failed = False
                tau2_handle = None

                if fallback:
                    # first-accept fallback: no sampler advanced, so one unbiased tau1 + tau2 segment from the
                    # anchor supplies the candidate (kept or rejected below like any other).
                    chosen = None
                    tau2_device = self.executor.devices[0]
                    tau2_seed = self._seed()
                    fb_clone = self.engine.clone_anchor(anchor)
                    try:
                        tau2_handle = self.engine.run_segment(
                            fb_clone, tau1 + tau2, randomize_velocities=True,
                            seed=tau2_seed, device=tau2_device,
                        )
                        if tau2_handle != fb_clone:
                            self.engine.release(fb_clone)
                            fb_clone = None                      # released: the except below must not do it again
                        tau2_coords = frame_coords(self.engine, tau2_handle)
                        tau2_cv, tau2_metric = self._evaluate(tau2_coords, cycle=cycle)
                        cand_handle, cand_coords, cand_cv, cand_metric = (
                            tau2_handle, tau2_coords, tau2_cv, tau2_metric,
                        )
                    except Exception as exc:  # noqa: BLE001 - one fallback, not the run
                        for stray in ((tau2_handle,) if fb_clone is None or fb_clone == tau2_handle else (tau2_handle, fb_clone)):
                            if stray is not None:
                                try:
                                    self.engine.release(stray)
                                except Exception:  # noqa: BLE001 - already failing
                                    pass
                        tau2_handle = None
                        tau2_failed = True
                        tau2_metric = np.nan
                        n_quarantined += 1
                        if self.verbosity:
                            print(f"Cycle {cycle}: fallback quarantined ({type(exc).__name__}: {exc}); anchor kept")
                        cand_handle, cand_coords, cand_cv, cand_metric = (
                            previous_anchor, anchor_coords, anchor_cv, anchor_metric,
                        )
                    if cand_handle != previous_anchor and self.reject_worse_anchor and cand_metric < anchor_metric:
                        self.engine.release(cand_handle)
                        cand_handle, cand_coords, cand_cv, cand_metric = (
                            previous_anchor, anchor_coords, anchor_cv, anchor_metric,
                        )
                    new_anchor, coords, cv, metric = cand_handle, cand_coords, cand_cv, cand_metric
                    for trial in trials:
                        self.engine.release(trial.handle)
                    need_replay = self.save_subframes and self.save_at != "final" and new_anchor != previous_anchor
                elif chosen_idx is None:
                    # Serial scheme, max_try reached, on_max_try="stay": keep the anchor.
                    for trial in trials:
                        self.engine.release(trial.handle)
                    chosen = None
                    new_anchor, coords, cv, metric = previous_anchor, anchor_coords, anchor_cv, anchor_metric
                    need_replay = False
                    tau2_device = None
                else:
                    chosen = trials[chosen_idx]

                    # ---- runner (tau2) from the chosen sampler ----
                    tau2_device = getattr(chosen, "device", None)
                    if tau2_device is None:
                        tau2_device = self.executor.devices[0]
                    tau2_seed = self._seed()
                    # The runner can fail for the same reasons a sampler can. Unlike a
                    # sampler it is not one of N, so there is nothing to select among --
                    # but the chosen sampler is itself a valid, already-scored state, so
                    # fall back to it. That is exactly the state reject_worse_tau2 keeps
                    # when the runner merely comes out worse.
                    tau2_handle = None
                    try:
                        tau2_handle = self.engine.run_segment(
                            chosen.handle, tau2, randomize_velocities=self.runner_velocities == "fresh",
                            seed=tau2_seed, device=tau2_device,
                        )
                        tau2_coords = frame_coords(self.engine, tau2_handle)
                        tau2_cv, tau2_metric = self._evaluate(tau2_coords, cycle=cycle)
                        tau2_failed = False
                    except Exception as exc:  # noqa: BLE001 - one runner, not the run
                        if tau2_handle is not None:
                            try:
                                self.engine.release(tau2_handle)
                            except Exception:  # noqa: BLE001 - already failing
                                pass
                        tau2_handle = None
                        tau2_failed = True
                        n_quarantined += 1
                        if self.verbosity:
                            print(f"Cycle {cycle}: runner quarantined "
                                  f"({type(exc).__name__}: {exc}); keeping the chosen sampler")

                    # ---- candidate selection (optional rejection of a worse runner) ----
                    if tau2_failed:
                        cand_handle, cand_coords, cand_cv, cand_metric = (
                            chosen.handle, chosen.coords, chosen.cv, chosen.metric,
                        )
                    elif self.reject_worse_tau2 and tau2_metric < chosen.metric:
                        cand_handle, cand_coords, cand_cv, cand_metric = (
                            chosen.handle, chosen.coords, chosen.cv, chosen.metric,
                        )
                        self.engine.release(tau2_handle)
                    else:
                        cand_handle, cand_coords, cand_cv, cand_metric = (
                            tau2_handle, tau2_coords, tau2_cv, tau2_metric,
                        )

                    # ---- optional rejection vs the existing anchor ----
                    if self.reject_worse_anchor and cand_metric < anchor_metric:
                        self.engine.release(cand_handle)
                        new_anchor, coords, cv, metric = (
                            previous_anchor, anchor_coords, anchor_cv, anchor_metric,
                        )
                    else:
                        new_anchor, coords, cv, metric = cand_handle, cand_coords, cand_cv, cand_metric

                    # ---- release everything we are not keeping ----
                    # Compare handles by value (==), not identity (is): handles may be
                    # plain ints (CPython caches only -5..256) or round-trip through a
                    # distributed executor, so `is` would leak or double-release.
                    for index, trial in enumerate(trials):
                        if trial.handle != new_anchor and not (index == chosen_idx and cand_handle == chosen.handle):
                            self.engine.release(trial.handle)

                    # When subframes are requested, replay the committed segment before
                    # releasing previous_anchor.  Capturing only every save_freq-th cycle
                    # creates a discontinuous trajectory because the intervening committed
                    # segments are skipped.
                    need_replay = self.save_subframes and self.save_at != "final" and new_anchor != previous_anchor

                if self.cycle_logger is not None:
                    self.cycle_logger.log_trials(cycle, trial_rows)
                    self.cycle_logger.log_cycle(dict(
                        cycle=cycle, scheme=self.scheme, n_trials=info["n_trials"], n_failed=info["n_failed"],
                        threshold=info["threshold"], anchor_metric=anchor_metric, record=record,
                        n_above_anchor=sum(1 for r in trial_rows if r.get("above_anchor")),
                        n_above_record=sum(1 for r in trial_rows if r.get("above_record")),
                        chosen_trial=None if chosen is None else chosen.index,
                        chosen_metric=None if chosen is None else chosen.metric,
                        chosen_prob=info["chosen_prob"], tau2_metric=tau2_metric, committed_metric=metric,
                        accepted=info["accepted"], censored=info["censored"],
                    ), coords=coords)

                if self.trial_log:
                    took_runner = chosen is not None and not tau2_failed
                    with open(self.trial_log, "a") as fh:
                        fh.write(json.dumps({
                            "cycle": cycle, "tau1": int(tau1), "tau2": int(tau2),
                            "anchor_metric": float(anchor_metric),
                            "trial_metrics": [float(t.metric) for t in trials],
                            "n_tried": int(info["n_trials"]), "fallback": bool(fallback),
                            "chosen": None if chosen is None else int(chosen_idx),
                            "sampler_metric": None if chosen is None else float(chosen.metric),
                            "runner_metric": float(tau2_metric) if took_runner else None,
                            "metric": float(metric),
                            **({"penalties": info["penalties"]} if info["penalties"] is not None else {}),
                        }) + "\n")

                anchor, anchor_coords, anchor_cv, anchor_metric = new_anchor, coords, cv, metric
                if self.memory is not None:
                    self.memory.add(coords)
                # The committed anchor is valid at every instant: the replaced one is
                # released only now that ``anchor`` points at its successor (unless the
                # subframe replay below still needs it).
                if (not need_replay and new_anchor != previous_anchor
                        and previous_anchor != initial_handle):
                    self.engine.release(previous_anchor)
                if (self.save_subframes and self.save_at != "final" and new_anchor == previous_anchor
                        and len(trajectory) > 0):
                    last_saved_cycle = cycle   # anchor unchanged: already the last saved state
                metric_history.append(metric)
                record = max(record, metric)
                last_cycle_done = cycle

                # Let adaptive progress variables (e.g. SPIB) buffer the path and
                # retrain on the fly. Done once per cycle on the committed anchor so
                # the CV is stable within a cycle's project/metric calls.
                observe = getattr(self.progress, "observe", None)
                if observe is not None:
                    observe(coords, cycle)

                if need_replay:
                    replay_handle = self.engine.clone_anchor(previous_anchor)
                    tau1_replay_handle = None
                    tau2_replay_handle = None
                    try:
                        tau1_result = self.engine.run_segment(
                            replay_handle, (tau1 + tau2) if fallback else tau1, randomize_velocities=True,
                            seed=tau2_seed if fallback else cycle_seeds[chosen.index], device=tau2_device,
                            save_subframes=True, subframe_stride=self.subframe_stride,
                        )
                        tau1_replay_handle, tau1_subframes = tau1_result

                        subframe_blocks = [tau1_subframes]
                        if new_anchor == tau2_handle and not fallback:
                            tau2_result = self.engine.run_segment(
                                tau1_replay_handle, tau2, randomize_velocities=self.runner_velocities == "fresh",
                                seed=tau2_seed, device=tau2_device,
                                save_subframes=True, subframe_stride=self.subframe_stride,
                            )
                            tau2_replay_handle, tau2_subframes = tau2_result
                            subframe_blocks.append(tau2_subframes)

                        nonempty_blocks = [block for block in subframe_blocks if len(block) > 0]
                        if nonempty_blocks:
                            save_subframe_block(np.concatenate(nonempty_blocks, axis=0), metric)

                    finally:
                        if tau2_replay_handle is not None:
                            self.engine.release(tau2_replay_handle)
                        if tau1_replay_handle is not None:
                            self.engine.release(tau1_replay_handle)
                        self.engine.release(replay_handle)
                        if new_anchor != previous_anchor and previous_anchor != initial_handle:
                            self.engine.release(previous_anchor)
                    last_saved_cycle = cycle

                if (self.save_at != "final" and not self.save_subframes
                        and (cycle + (self.save_at == "end")) % save_freq == 0):
                    save_frame(coords, anchor, metric)
                    last_saved_cycle = cycle
                if cycle % save_freq == 0 and self.verbosity:
                    extra = ""
                    if self.scheme == "serial":
                        extra = (f", probes={info['n_trials']}" + (" (censored)" if info["censored"] else "")
                                 + f", record={record:.4f}")
                    elif self.selection == "first_accept":
                        extra = f", tried={info['n_trials']}{' fallback' if fallback else ''}"
                    print(f"Cycle {cycle}: metric={metric:.4f}{extra}, CV={cv}")

                if ckpt_freq > 0 and cycle % ckpt_freq == 0 and storage is not None:
                    last_ckpt_cycle = cycle
                    storage.save_checkpoint(
                        cycle=cycle,
                        rng_state=self.rng.bit_generator.state,
                        anchor_coords=np.asarray(anchor_coords),
                        anchor_box=getattr(anchor_coords, "box", None),
                        anchor_cv=anchor_cv,
                        anchor_metric=anchor_metric,
                        metric_history=metric_history,
                    )
                    if self.memory is not None:
                        self._save_memory(checkpoint_path, cycle)

                # Either trigger flushes: every flush_freq completed cycles, or once
                # flush_interval_s has elapsed (slow cycles). One monotonic() call
                # per cycle is the whole cost of the time check.
                if ((eff_flush > 0 and (cycle + 1) % eff_flush == 0)
                        or (self.flush_interval_s > 0
                            and time.monotonic() - last_flush_t >= self.flush_interval_s)):
                    flush()
                    last_flush_t = time.monotonic()

                if call_with_box(self.convergence_fn, coords):
                    converged_at = cycle
                    # the converged frame is kept by finalize() (always saves the last state)
                    if self.verbosity:
                        print(f"Converged at cycle {cycle}")
                    break
        except BaseException:
            # Interrupted (Ctrl-C or an engine failure): the anchor is only advanced
            # at the end of a cycle, so it is a complete, consistent state. Persist
            # what exists, release the files, then propagate.
            try:
                finalize(do_flush=True)
            finally:
                close_outputs()
            raise
        try:
            finalize(do_flush=False)
        except BaseException:
            close_outputs()
            raise

        if n_quarantined:
            # Always reported, not gated on verbosity: silently dropping trials
            # would change the effective swarm size without the user knowing.
            print(f"Note: {n_quarantined} trial(s) were quarantined after failing; "
                  "the affected cycles selected from fewer samplers.")
        if n_censored:
            print(f"Note: {n_censored} serial cycle(s) reached max_try={self.max_try} without an "
                  f"accepted probe (on_max_try={self.on_max_try!r}).")
        if self.verbosity:
            tail = f" (converged at {converged_at})" if converged_at is not None else ""
            print(f"Final metric: {anchor_metric:.4f}{tail}")

        close_outputs()

        if collect_seeds:
            return np.asarray(trajectory), np.asarray(metric_history), seed_handles
        return np.asarray(trajectory), np.asarray(metric_history)
