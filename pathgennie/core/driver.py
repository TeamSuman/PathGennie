"""Backend-independent PathGennie adaptive-sampling driver.

This is the single implementation of the cycle that the OpenMM, AMBER and
GROMACS backends previously each carried their own copy of:

    for cycle in range(max_cycle):
        run N samplers (tau1) from the anchor with fresh velocities   # swarm
        score each by progress in CV space and softmax-select one     # selection (selection="softmax")
          or take the first that advances, else a tau1+tau2 fallback  # (selection="first_accept")
        extend the chosen sampler for tau2 (runner)                   # commit
        update the anchor, optionally rejecting a worse candidate
        check convergence

The swarm is evaluated through a :class:`ParallelExecutor`, so spreading the
``N`` trials across multiple GPUs is a matter of passing a device pool — the
selection/anchor logic here is untouched by the degree of parallelism.

Correctness fixes relative to the original backends:

* a single master RNG (``seed``) drives both per-segment seeds and the selection
  draw, so a run is reproducible;
* the final, converged frame is always saved (the OpenMM loop could skip it when
  ``cycle % save_freq != 0``);
* trial handles are released each cycle so scratch usage stays bounded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional

import json
import os
import warnings

import numpy as np

from .engine import Engine, Handle
from .parallel import ParallelExecutor, SerialExecutor
from .progress import ProgressVariable
from .memory import SelectionMemory
from .selection import softmax_select

__all__ = ["PathGennieDriver", "TrialResult"]


@dataclass
class TrialResult:
    handle: Handle
    cv: np.ndarray
    metric: float
    coords: np.ndarray
    device: Optional[int] = None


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
        self.selection = selection
        self.accept_batch = max(0, int(accept_batch))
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
        # trial_log: path of a JSON-lines file, one line per cycle with the metric of every sampler run, which
        # one was taken, and the metric after tau2. It gives acceptance, gain and the gain kept after relaxation
        # per cycle (phaseX/TUNING_STRATEGY.md, 18 Nov 2026). Appended to, so a resumed run continues the file.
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
        # tau2 must never exceed tau1. tau1 is the exploratory push across the barrier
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
                anchor_coords = ckpt["anchor_coords"]
                anchor_cv = ckpt["anchor_cv"]
                anchor_metric = float(ckpt["anchor_metric"])
                anchor = self.engine.create_handle(anchor_coords)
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
                anchor_coords = self.engine.get_coords(anchor)
                anchor_cv, anchor_metric = self._evaluate(anchor_coords, cycle=0)
            storage = HDF5Storage(checkpoint_path)
        else:
            anchor = initial_handle
            anchor_coords = self.engine.get_coords(anchor)
            anchor_cv, anchor_metric = self._evaluate(anchor_coords, cycle=0)
            storage = None
        if self.memory is not None and not resumed_memory:
            self.memory.add(anchor_coords)

        def save_frame(coords: np.ndarray, handle: Handle, metric_val: float) -> None:
            trajectory.append(coords.copy())
            if collect_seeds:
                seed_handles.append(self.engine.clone_anchor(handle))
            if storage is not None:
                storage.append("trajectory", coords)
                storage.append("metric", np.array([metric_val]))

        def save_subframe_block(frames: np.ndarray, metric_val: float) -> None:
            for frame in np.asarray(frames):
                trajectory.append(frame.copy())
                if collect_seeds:
                    seed_handles.append(self.engine.create_handle(frame))
                if storage is not None:
                    storage.append("trajectory", frame)
                    storage.append("metric", np.array([metric_val]))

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
                coords = self.engine.get_coords(seg)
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
            return TrialResult(handle=seg, cv=cv, metric=metric, coords=coords, device=device)

        converged_at: Optional[int] = None
        n_quarantined = 0
        for cycle in range(start_cycle, max_cycle):
            previous_anchor = anchor

            # Draw all per-trial seeds up front on the main thread so the
            # seed -> trial mapping is deterministic regardless of executor
            # scheduling (numpy's Generator is not thread-safe). This makes a
            # seeded run reproducible under ThreadDevicePool, matching Serial.
            cycle_seeds = [self._seed() for _ in range(max_trial)]
            fallback = False
            if self.selection == "first_accept":
                trials, chosen_idx, n_bad, n_tried = [], None, 0, 0
                step = self.accept_batch or max_trial
                for lo in range(0, max_trial, step):
                    idx = list(range(lo, min(lo + step, max_trial)))
                    batch = self.executor.map(worker, idx)
                    n_tried += len(idx)
                    for t in batch:                     # map preserves order: lowest index first
                        if t is None:
                            n_bad += 1
                            continue
                        trials.append(t)
                        if chosen_idx is None and t.metric > anchor_metric:
                            chosen_idx = len(trials) - 1
                    if chosen_idx is not None:
                        break
                all_trials = [None] * n_bad + trials     # for the quarantine count below
                fallback = chosen_idx is None
            else:
                all_trials = self.executor.map(worker, list(range(max_trial)))
                trials = [t for t in all_trials if t is not None]
                n_tried = max_trial
            if not trials:
                raise RuntimeError(
                    f"all {max_trial} trials failed at cycle {cycle}; the run cannot "
                    "continue. Quarantining individual trials is deliberate, but a "
                    "wholly failed cycle indicates a systematic problem (bad "
                    "topology, missing executable, exhausted scratch) rather than an "
                    "unlucky segment."
                )
            n_quarantined += len(all_trials) - len(trials)
            if self.selection != "first_accept":
                metrics = np.array([t.metric for t in trials], dtype=float)
                if self.memory is not None:
                    penalties = [self.memory.penalty(t.coords) for t in trials]
                    metrics = metrics - np.asarray(penalties, dtype=float)
                chosen_idx = softmax_select(metrics, self.sigma, self.rng)
            chosen = None if fallback else trials[chosen_idx]

            if fallback:
                # first-accept fallback: no sampler advanced, so one unbiased tau1 + tau2 segment from the anchor
                # supplies the candidate (kept or rejected below like any other).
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
                    tau2_coords = self.engine.get_coords(tau2_handle)
                    tau2_cv, tau2_metric = self._evaluate(tau2_coords, cycle=cycle)
                    cand_handle, cand_coords, cand_cv, cand_metric = (
                        tau2_handle, tau2_coords, tau2_cv, tau2_metric,
                    )
                except Exception as exc:  # noqa: BLE001 - one fallback, not the run
                    try:
                        self.engine.release(fb_clone)
                    except Exception:  # noqa: BLE001
                        pass
                    tau2_handle = None
                    n_quarantined += 1
                    if self.verbosity:
                        print(f"Cycle {cycle}: fallback quarantined ({type(exc).__name__}: {exc}); anchor kept")
                    cand_handle, cand_coords, cand_cv, cand_metric = (
                        anchor, anchor_coords, anchor_cv, anchor_metric,
                    )
            else:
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
                    tau2_coords = self.engine.get_coords(tau2_handle)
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
            need_replay = self.save_subframes and new_anchor != previous_anchor
            if not need_replay:
                if new_anchor != previous_anchor and previous_anchor != initial_handle:
                    self.engine.release(previous_anchor)

            if self.trial_log:
                took_runner = (not fallback) and (not tau2_failed)
                with open(self.trial_log, "a") as fh:
                    fh.write(json.dumps({
                        "cycle": cycle, "tau1": int(tau1), "tau2": int(tau2),
                        "anchor_metric": float(anchor_metric),
                        "trial_metrics": [float(t.metric) for t in trials],
                        "n_tried": int(n_tried), "fallback": bool(fallback),
                        "chosen": None if fallback else int(chosen_idx),
                        "sampler_metric": None if fallback else float(chosen.metric),
                        "runner_metric": float(tau2_metric) if took_runner else None,
                        "metric": float(metric),
                        **({"penalties": [float(p) for p in penalties]} if self.memory is not None else {}),
                    }) + "\n")

            anchor, anchor_coords, anchor_cv, anchor_metric = new_anchor, coords, cv, metric
            metric_history.append(metric)
            if self.memory is not None:
                self.memory.add(coords)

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
                        seed=tau2_seed if fallback else cycle_seeds[chosen_idx], device=tau2_device,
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

            if cycle % save_freq == 0:
                if not self.save_subframes:
                    save_frame(coords, anchor, metric)
                    last_saved_cycle = cycle
                if self.verbosity:
                    extra = (f", tried={n_tried}{' fallback' if fallback else ''}"
                             if self.selection == "first_accept" else "")
                    print(f"Cycle {cycle}: metric={metric:.4f}, CV={cv}{extra}")

            if ckpt_freq > 0 and cycle % ckpt_freq == 0 and storage is not None:
                storage.save_checkpoint(
                    cycle=cycle,
                    rng_state=self.rng.bit_generator.state,
                    anchor_coords=anchor_coords,
                    anchor_cv=anchor_cv,
                    anchor_metric=anchor_metric,
                    metric_history=metric_history,
                )
                if self.memory is not None:
                    side = f"{checkpoint_path}.memory.json"            # written whole, then renamed: never half a file
                    with open(side + ".tmp", "w") as fh:
                        json.dump({"cycle": int(cycle), **self.memory.state()}, fh)
                    os.replace(side + ".tmp", side)

            if self.convergence_fn(coords):
                converged_at = cycle
                if last_saved_cycle != cycle:  # always keep the converged frame
                    save_frame(coords, anchor, metric)
                if self.verbosity:
                    print(f"Converged at cycle {cycle}")
                break

        if n_quarantined:
            # Always reported, not gated on verbosity: silently dropping trials
            # would change the effective swarm size without the user knowing.
            print(f"Note: {n_quarantined} trial(s) were quarantined after failing; "
                  "the affected cycles selected from fewer samplers.")
        if self.verbosity:
            tail = f" (converged at {converged_at})" if converged_at is not None else ""
            print(f"Final metric: {anchor_metric:.4f}{tail}")

        if storage is not None:
            storage.close()

        if collect_seeds:
            return np.asarray(trajectory), np.asarray(metric_history), seed_handles
        return np.asarray(trajectory), np.asarray(metric_history)
