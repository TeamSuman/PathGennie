from __future__ import annotations

import json
import multiprocessing
import os
import time
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

import numpy as np

from .pathcv import PathCV
# Type-only: potentials.py imports OpenMM, and refinement itself does not need it.
# Kept out of the runtime import graph so AMBER/GROMACS (hence QM/MM) can refine.
# ensemblerefiner itself is torch-free at import; the consensus step uses torch
# only if it is installed (nn_backend="auto"/"torch"), else a NumPy fallback.
if TYPE_CHECKING:  # pragma: no cover
    from .potentials import Potential2D
from .principal_curve import PrincipalCurve


@dataclass
class PathRefinementConfig:
    n_iterations: int = 10
    n_trajectories: int = 5
    pathgennie_tau1: int = 10
    pathgennie_tau2: int = 40
    pathgennie_max_trial: int = 10
    pathgennie_max_cycle: int = 500
    pathgennie_tol_target: float = 0.05
    keep_endpoints: bool = True
    project_to_real: bool = False  # Snap refined path nodes to nearest physical trajectory frames
    seed: int = 42
    nn_epochs: int = 2000
    nn_hidden_dim: int = 128
    device: str = "cpu"
    # Consensus-network backend: "auto" (torch if importable, else NumPy), "numpy", "torch".
    # Use "numpy" when torch would crash the process (e.g. PLUMED + libtorch): it never imports torch.
    nn_backend: str = "auto"
    verbosity: int = 1
    # --- Parallel walker settings ---
    convergence_tol: float = 1e-3  # max node displacement, in FEATURE-SPACE units
    n_workers: int = 1   # Number of parallel worker processes (1 = serial)
    worker_device: int = 0  # GPU DeviceIndex for each worker simulation
    # --- Optional cost controls (all off by default: behaviour is unchanged) ---
    # "Evaluations" are MD steps = force evaluations, as counted by the engine.
    # max_total_evals: stop cleanly once this many are spent (across all walkers and
    #   iterations) and return the best path so far with ``budget_hit=True``. Walkers
    #   are given at most the remaining budget, so the cap is not overshot.
    # max_walker_evals: cap on one walker; it stops (keeping its partial trajectory)
    #   before a PathGennie cycle that would exceed it.
    # stall_steps: drop a walker whose progress s (position along the current path,
    #   0 -> 1) has not improved by more than ``stall_tol`` within this many force
    #   evaluations, counting every MD step including discarded trial segments (not
    #   only committed steps); its trajectory is discarded. Checked once per cycle.
    # The caps are enforced exactly for the built-in OpenMM walker; an injected
    # ``sampler`` is charged what it reports (return ``(traj, n_evals)``) or else an
    # estimate of len(traj) cycles, and can only be stopped between walkers.
    max_total_evals: Optional[int] = None
    max_walker_evals: Optional[int] = None
    stall_steps: Optional[int] = None
    stall_tol: float = 1e-3


@dataclass
class RefinementResult:
    initial_path: np.ndarray
    refined_path: np.ndarray
    path_history: List[np.ndarray]
    converged: bool
    n_iterations_run: int
    metadata: Dict[str, Any]
    timing: Optional[Dict[str, float]] = None  # Per-iteration wall-clock seconds
    n_evals: int = 0            # force evaluations (MD steps) actually used by walkers
    budget_hit: bool = False    # True if refinement stopped on max_total_evals
    n_walkers_stalled: int = 0  # walkers dropped by stall detection
    n_walkers_truncated: int = 0  # walkers dropped for stopping on max_walker_evals / budget share

    def save(self, directory: str):
        os.makedirs(directory, exist_ok=True)
        np.save(os.path.join(directory, "initial_path.npy"), self.initial_path)
        np.save(os.path.join(directory, "refined_path.npy"), self.refined_path)
        np.savez_compressed(
            os.path.join(directory, "path_history.npz"),
            **{f"iter_{i}": p for i, p in enumerate(self.path_history)},
        )
        with open(os.path.join(directory, "metadata.json"), "w") as f:
            json.dump({**self.metadata, "n_evals": self.n_evals,
                       "budget_hit": self.budget_hit,
                       "n_walkers_stalled": self.n_walkers_stalled,
                       "n_walkers_truncated": self.n_walkers_truncated}, f, indent=2)
        if self.timing:
            with open(os.path.join(directory, "timing.json"), "w") as f:
                json.dump(self.timing, f, indent=2)

    def plot(self, filename: str, potential: Optional[Potential2D] = None):
        from .plotting import plot_initial_vs_refined
        plot_initial_vs_refined(self, potential, filename)


# ---------------------------------------------------------------------------
# Top-level worker function (must be module-level to be picklable by multiprocessing)
# ---------------------------------------------------------------------------

class _WalkerResult(tuple):
    """``(traj, n_evals, stalled)`` plus a ``truncated`` flag (stopped by its eval cap
    before reaching the target). A tuple subclass so 3-way unpacking and equality
    with plain tuples keep working."""
    truncated: bool = False


def _walker_result(traj, n_evals, stalled, truncated=False) -> "_WalkerResult":
    r = _WalkerResult((traj, n_evals, stalled))
    r.truncated = bool(truncated)
    return r


def _run_single_trajectory(args):
    """Run one walker; return its trajectory (or ``None``). See :func:`_run_walker`."""
    return _run_walker(args)[0]


def _run_walker(args):
    """
    Worker function that runs a single PathGennie trajectory in an isolated
    process. Creates its own OpenMM Simulation from scratch so there is zero
    shared state with the parent or sibling workers.

    Args:
        args: tuple of
            (potential, config, path_cv, start_pt, worker_seed, feature_fn
             [, eval_cap])

    Returns:
        ``(traj, n_evals, stalled)``: ``traj`` is an (T, D) feature-space
        trajectory or None (empty, stalled or never started); ``n_evals`` the MD
        steps (force evaluations) used.
    """
    potential, config, path_cv, start_pt, worker_seed, feature_fn = args[:6]
    eval_cap = args[6] if len(args) > 6 else config.max_walker_evals
    cycle_cost = config.pathgennie_max_trial * config.pathgennie_tau1 + config.pathgennie_tau2
    if eval_cap is not None and eval_cap < cycle_cost:
        return _walker_result(None, 0, False)  # not even one full cycle fits

    # Create a brand-new independent Simulation inside this worker process.
    # This is the key: each process gets its own system + integrator + context.
    sim = potential.create_simulation(
        seed=worker_seed,
        device=config.worker_device,
    )

    # Rebuild projection / convergence callables that capture the local sim.
    target_cv = np.array([1.0])

    def _project_fn(coords, path_cv):
        features = feature_fn(coords)
        s, z = path_cv.compute(np.atleast_2d(features))
        return np.array([s])

    guard = {"best_s": -np.inf, "best_at": 0, "stalled": False, "truncated": False}

    def _converge_fn(coords, path_cv, target):
        features = feature_fn(coords)
        s, z = path_cv.compute(np.atleast_2d(features))
        if float(s) >= float(target[0]) - config.pathgennie_tol_target:
            return True
        # Optional cost controls; called once per committed cycle.
        used = pathgennie.engine.steps_run
        if float(s) > guard["best_s"] + config.stall_tol:
            guard["best_s"], guard["best_at"] = float(s), used
        elif config.stall_steps is not None and used - guard["best_at"] >= config.stall_steps:
            guard["stalled"] = True
            return True
        # Stop before a cycle that could exceed the cap (target not reached: truncated).
        if eval_cap is not None and used + cycle_cost > eval_cap:
            guard["truncated"] = True
            return True
        return False

    # Imported here rather than at module scope: refinement itself is
    # engine-agnostic, and only this default OpenMM sampler needs OpenMM.
    from pathgennie.backends.openmm import PathGennieMD

    pathgennie = PathGennieMD(
        simulation=sim,
        projection_fn=_project_fn,
        projection_args={"path_cv": path_cv},
        mode="target",
        target_projection=target_cv,
        convergence_fn=_converge_fn,
        convergence_args={"path_cv": path_cv, "target": target_cv},
        temperature=300.0,
    )

    initial_pos = np.zeros((1, 3))
    initial_pos[0, :2] = start_pt

    traj, _ = pathgennie.run(
        initial_pos=initial_pos,
        tau1=config.pathgennie_tau1,
        tau2=config.pathgennie_tau2,
        max_trial=config.pathgennie_max_trial,
        max_cycle=config.pathgennie_max_cycle,
        verbosity=0,  # suppress per-worker output
    )

    n_evals = int(pathgennie.engine.steps_run)
    if guard["stalled"]:
        return _walker_result(None, n_evals, True)  # no progress: drop the walker
    if len(traj) == 0:
        return _walker_result(None, n_evals, False, guard["truncated"])

    # Convert Angstrom trajectory frames → 2D feature space
    traj_features = np.array([feature_fn(pt) for pt in traj])
    return _walker_result(traj_features, n_evals, False, guard["truncated"])


# ---------------------------------------------------------------------------
# Default feature function — must be module-level to be picklable
# ---------------------------------------------------------------------------

def _default_feature_fn(coords: np.ndarray) -> np.ndarray:
    """Maps (N_atoms, 3) Angstrom coords → 2D Muller-Brown feature vector."""
    return coords[0, :2] / 10.0


# ---------------------------------------------------------------------------
# PathRefiner
# ---------------------------------------------------------------------------

class PathRefiner:
    """Iterative path refiner using PathGennieMD and NN smoothing.

    Supports parallel trajectory walkers via ``config.n_workers``.
    When ``n_workers > 1``, each walker runs in a separate process with its
    own OpenMM Simulation context, giving near-linear speedup for CPU-based
    potentials (e.g. Muller-Brown).
    """

    def __init__(self, potential: Potential2D, config: PathRefinementConfig, feature_fn=None,
                 sampler=None):
        """
        ``sampler`` decouples refinement from any particular MD engine. It is a
        callable ``sampler(path_cv, start_pt, seed) -> np.ndarray | None`` returning
        one trajectory in feature space. Leave it ``None`` to keep the historical
        behaviour: an OpenMM ``PathGennieMD`` walker built from ``potential``,
        run in a spawned process per walker.

        Supplying a sampler lets AMBER/GROMACS (and hence QM/MM) drive the
        exploration step, which is otherwise impossible because the default path
        hardcodes OpenMM. The refinement mathematics -- PrincipalCurve, the NN
        consensus and PathCV -- is already engine-independent.
        """
        self.potential = potential
        self.config = config
        self.sampler = sampler
        self.n_evals = 0             # force evaluations (MD steps) used by walkers so far
        self.n_stalled = 0           # walkers dropped by stall detection
        self.n_truncated = 0         # walkers dropped for stopping on an eval cap
        self.nn_backend_resolved: Optional[str] = None
        self.budget_exhausted = False
        self._share_capped = False
        # Parent keeps one simulation for quick CV evaluation -- only meaningful
        # for the built-in OpenMM path, so skip it when a sampler is injected.
        self.simulation = (
            None if sampler is not None
            else self.potential.create_simulation(seed=config.seed)
        )

        # Use module-level default so feature_fn is always picklable
        if feature_fn is None:
            self.feature_fn = _default_feature_fn
        else:
            self.feature_fn = feature_fn

    def _project_fn(self, coords: np.ndarray, path_cv: PathCV) -> np.ndarray:
        # coords from PathGennieMD will be (N_atoms, 3) in Angstroms
        features = self.feature_fn(coords)
        s, z = path_cv.compute(np.atleast_2d(features))
        return np.array([s])

    def _converge_fn(self, coords: np.ndarray, path_cv: PathCV, target: np.ndarray) -> bool:
        features = self.feature_fn(coords)
        s, z = path_cv.compute(np.atleast_2d(features))
        return float(s) >= float(target[0]) - self.config.pathgennie_tol_target

    def _collect_trajectories(self, path_cv: PathCV, start_pt: np.ndarray, it_seed: int,
                              budget: Optional[int] = None) -> List[np.ndarray]:
        """Run n_trajectories walkers, either serially or in parallel.

        ``budget`` (evaluations left) limits what the walkers may spend; walkers
        that would not fit are skipped. Each walker still to run gets an equal share
        (``remaining // walkers_left``) of what is left, so the result does not depend
        on ``n_workers``. Spending is added to ``self.n_evals`` and stalled walkers to
        ``self.n_stalled``; ``self.budget_exhausted`` is set only when walkers were
        skipped because the remaining budget could not fund one full cycle each.
        """
        cfg = self.config
        n = cfg.n_trajectories
        n_workers = min(cfg.n_workers, n)  # never spawn more than needed
        cycle_cost = cfg.pathgennie_max_trial * cfg.pathgennie_tau1 + cfg.pathgennie_tau2
        left = [budget]  # mutable: evaluations still available

        def remaining():
            return None if left[0] is None else max(0, left[0])

        out: List[np.ndarray] = []

        if self.sampler is not None:
            # Injected engine: call it directly. Engines such as AMBER already
            # parallelise their own swarm internally and are not picklable across
            # a spawned Pool, so walkers are collected serially here. Charged what the
            # sampler reports via ``(traj, n_evals)``, else len(traj) cycles.
            for i in range(n):
                if left[0] is not None and left[0] < cycle_cost:
                    self.budget_exhausted = True
                    break
                r = self.sampler(path_cv, start_pt, it_seed + i)
                if isinstance(r, tuple):
                    r, used = r[0], int(r[1])
                else:
                    used = 0 if r is None else len(r) * cycle_cost
                self.n_evals += used
                if left[0] is not None:
                    left[0] -= used
                if r is not None and len(r) > 0:
                    out.append(r)
            return out

        def make_args(trj_idx, cap):
            if cap is not None and (cfg.max_walker_evals is None or cap <= cfg.max_walker_evals):
                self._share_capped = True  # this walker's cap comes from the budget share
            if cfg.max_walker_evals is not None:
                cap = cfg.max_walker_evals if cap is None else min(cap, cfg.max_walker_evals)
            return (self.potential, cfg, path_cv, start_pt,
                    it_seed + trj_idx,   # unique seed per walker
                    self.feature_fn, cap)

        def absorb(results):
            for res in results:
                traj, used, stalled = res
                self.n_evals += used
                if left[0] is not None:
                    left[0] -= used
                self.n_stalled += int(stalled)
                if traj is not None and getattr(res, "truncated", False):
                    # Stopped by its cap (max_walker_evals / budget share) before the
                    # target: an incomplete path must not feed the consensus.
                    self.n_truncated += 1
                    traj = None
                if traj is not None:
                    out.append(traj)

        # Serial: one walker at a time. Parallel with a budget: waves of n_workers so
        # each wave sees what the previous one spent. Parallel without a budget: one
        # map over all walkers (no barrier between waves).
        if n_workers <= 1:
            chunk = 1
        elif budget is None:
            chunk = n
        else:
            chunk = n_workers
        pool = None
        if n_workers > 1:
            ctx = multiprocessing.get_context("spawn")  # 'spawn' is safe with CUDA
            pool = ctx.Pool(processes=n_workers)
        clean = False
        try:
            for lo in range(0, n, chunk):
                idxs = list(range(lo, min(lo + chunk, n)))
                rem = remaining()
                share = None if rem is None else rem // (n - lo)
                if share is not None and share < cycle_cost:
                    self.budget_exhausted = True
                    break
                args = [make_args(i, share) for i in idxs]
                if pool is None:
                    absorb([_run_walker(a) for a in args])
                else:
                    absorb(pool.map(_run_walker, args))
            clean = True
        finally:
            if pool is not None:
                if clean:
                    pool.close()
                else:  # exception / KeyboardInterrupt: do not wait for running walkers
                    pool.terminate()
                pool.join()
        return out

    def refine(self, initial_path: np.ndarray) -> RefinementResult:
        # initial_path is (N, 2)
        initial_path = np.asarray(initial_path)
        path_history = [initial_path.copy()]
        current_path = initial_path.copy()

        pc = PrincipalCurve(n_images=len(initial_path), verbose=(self.config.verbosity > 1))

        start_pt = current_path[0]
        end_pt = current_path[-1]

        target_cv = np.array([1.0])  # Normalized s reaches 1.0 at the end

        per_iter_times: Dict[str, float] = {}
        n_workers_actual = min(self.config.n_workers, self.config.n_trajectories)
        converged = False
        budget_hit = False
        n_run = 0
        cycle_cost = (self.config.pathgennie_max_trial * self.config.pathgennie_tau1
                      + self.config.pathgennie_tau2)
        self.n_evals = 0
        self.n_stalled = 0
        self.n_truncated = 0
        self.budget_exhausted = False
        self._share_capped = False
        total = self.config.max_total_evals

        for it in range(self.config.n_iterations):
            if total is not None and total - self.n_evals < cycle_cost:
                budget_hit = True  # not enough left for even one cycle: do not start
                break
            n_run += 1
            if self.config.verbosity > 0:
                print(f"--- Iteration {it + 1}/{self.config.n_iterations} "
                      f"[{n_workers_actual} worker(s)] ---")

            path_cv = PathCV(
                current_path[:, np.newaxis, :],  # (N, 1, 2)
                enforce_equidistance=False,
                normalize_output=True,
            )

            # Unique seed per iteration so different iterations explore differently
            it_seed = self.config.seed + it * self.config.n_trajectories

            t0 = time.perf_counter()
            n_trunc_before = self.n_truncated
            traj_list = self._collect_trajectories(
                path_cv, start_pt, it_seed,
                budget=None if total is None else total - self.n_evals)
            t_walkers = time.perf_counter() - t0

            if self.config.verbosity > 0:
                print(f"  Walkers: {len(traj_list)}/{self.config.n_trajectories} "
                      f"succeeded in {t_walkers:.1f}s")

            if self.budget_exhausted:
                budget_hit = True
            if not traj_list:
                # No usable iteration happened: don't count it, so that
                # n_iterations_run == len(path_history) - 1 always holds.
                n_run -= 1
                if self.n_truncated > n_trunc_before:
                    # Every walker was cut short by its cap; each further iteration
                    # would be truncated identically, so stop instead of repeating it.
                    if self._share_capped:
                        budget_hit = True  # the cap was the budget share
                        print("Warning: all walkers were truncated by their budget share; "
                              "stopping (increase max_total_evals).")
                    else:
                        print("Warning: all walkers were truncated by max_walker_evals; "
                              "stopping (increase max_walker_evals).")
                elif not budget_hit:
                    print("Warning: No trajectories generated.")
                break

            # Smooth individual trajectories with PrincipalCurve
            smooth_paths = []
            for traj_2d in traj_list:
                smooth_path = pc.fit(traj_2d)
                smooth_paths.append(smooth_path)

            # Refine ensemble with NN
            if self.config.verbosity > 0:
                print("  Training NN refiner...")

            t1 = time.perf_counter()
            from .ensemblerefiner import make_ensemble_refiner

            from .ensemblerefiner import resolve_backend
            self.nn_backend_resolved = resolve_backend(self.config.nn_backend)
            refiner = make_ensemble_refiner(
                backend=self.nn_backend_resolved,
                hidden_dim=self.config.nn_hidden_dim, device=self.config.device,
                seed=self.config.seed,
            )

            # Format for EnsemblePathRefinerFast: (T, N, D)
            smooth_paths_3d = [p[:, np.newaxis, :] for p in smooth_paths]

            refiner.fit(
                trajectories=smooth_paths_3d,
                epochs=self.config.nn_epochs,
                start=start_pt[np.newaxis, :] if self.config.keep_endpoints else None,
                end=end_pt[np.newaxis, :] if self.config.keep_endpoints else None,
                verbosity=self.config.verbosity > 1,
                patience=50,
            )
            t_nn = time.perf_counter() - t1

            refined_path_3d = refiner.transform(
                n_points=len(initial_path),
                project_to_real=self.config.project_to_real
            )
            current_path = refined_path_3d[:, 0, :]

            if self.config.keep_endpoints:
                current_path[0] = start_pt
                current_path[-1] = end_pt

            path_history.append(current_path.copy())

            per_iter_times[f"iter_{it+1}_walkers_s"] = round(t_walkers, 2)
            per_iter_times[f"iter_{it+1}_nn_s"] = round(t_nn, 2)

            # Convergence check (Frechet distance or simple max norm)
            diff = np.max(np.linalg.norm(current_path - path_history[-2], axis=1))
            if self.config.verbosity > 0:
                print(f"  Max path update: {diff:.4f}")

            # Tolerance must match the feature space's units. The old hardcoded 1e-3 is
            # sensible for a normalised or toy-potential space, but this project's features
            # are raw Angstrom, where the swarm-string ground truth still moves ~0.05 A per
            # iteration at convergence -- so 1e-3 is ~50x below the method's own noise floor
            # and unreachable by construction.
            if diff < self.config.convergence_tol:
                print("Converged.")
                converged = True
                break
            if budget_hit:
                break

        return RefinementResult(
            initial_path=initial_path,
            refined_path=current_path,
            path_history=path_history,
            converged=converged,
            n_iterations_run=n_run,
            metadata={**asdict(self.config), "nn_backend_resolved": self.nn_backend_resolved},
            timing=per_iter_times,
            n_evals=self.n_evals,
            budget_hit=budget_hit,
            n_walkers_stalled=self.n_stalled,
            n_walkers_truncated=self.n_truncated,
        )
