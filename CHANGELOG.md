# Changelog

All notable changes to PathGennie are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims to
follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Merged (14 Dec 2026): the `qmmm` branch into `main`
- The driver now carries both option sets. From `qmmm`: `selection="first_accept"` with `accept_batch`, `trial_log`,
  `memory` (selection memory) and `runner_velocities`. From `main`: `scheme="serial"`, `cycle_logger`, `save_at`,
  flushing, restart file and clean stop. `first_accept` and `memory` belong to `scheme="parallel"`; combining them
  with `scheme="serial"` raises. `runner_velocities` applies to both schemes. A clean stop also writes the memory
  side file. `first_accept` (fallback: one unbiased tau1 + tau2 segment) and the serial scheme (record threshold,
  censoring) overlap in purpose and are both kept; unifying them is a follow-up.
- RRT and RRT-Connect pass each frame's periodic box to `cv_fn` (as `main` did for the old RRT).
- Amber front end: metrics are written before the trajectory, both atomically.
- Seeded OpenMM trajectories differ from earlier `qmmm` runs (context seed derivation of PR 15).
- Fixed against `qmmm`: the subframe replay used the index among the surviving trials as the seed index, so a
  cycle with a quarantined trial replayed the wrong sampler; it now uses the sampler's own index.
- `selection`, `accept_batch`, `runner_velocities` and `trial_log` are declared in the config and read by all three
  front ends (before: Amber only; elsewhere they were silently ignored). Selection memory, RRT join space (`x_fn`)
  and the probe receive the frame's periodic box.
- Tests: `tests/test_driver_merged_features.py`.

### Added
- **String refiners** (`pathrefinement/string.py`): `MeanForceString` (restrained-mean update, Rosta et al. 2011) and
  `SwarmString` (Pan, Sezer and Roux 2008) refine a path in CV space to the minimum free-energy path. Engine-agnostic
  (the dynamics are a callable), NumPy only, with a reference `LangevinSampler` for analytic potentials. The
  mean-force update takes the metric tensor of the CVs from the sampler; periodic CVs, fixed or free end images and
  sampler-reported force calls are supported. The swarm drift is taken per trajectory (end minus start); the update is
  not projected by default (simplified string); the stopping rule tests the net drift over a window. The walker
  protocol (`PathRefiner`) is unchanged and stays the default. Tests: `tests/test_string_refiners.py`. Example:
  `examples/refinement_comparison/`. Docs: `docs/string-refiners.md`, with a measured comparison of the refiners.
- **Runner velocity option** (29 Nov 2026; `PathGennieDriver(runner_velocities="continue"|"fresh")`). "fresh" runs the
  tau2 runner from fresh Maxwell-Boltzmann velocities at the chosen sampler's end coordinates; samplers and the seed
  stream are unchanged; the subframe replay runs the runner by the same rule. Default "continue" leaves the driver
  unchanged. Tests: `tests/test_driver_runner_velocities.py`.
  Molecular test: phaseX/TS8 (no cooling on PM6).
- **Selection memory for the target-mode driver** (28 Nov 2026; `core/memory.py`, `PathGennieDriver(memory=...)`).
  `SelectionMemory(features, cell, weight)` counts committed anchors per grid cell of a feature space; with it the
  softmax selection uses `metric - weight * ln(1 + n)` for each trial, n = anchors already in the trial end's cell.
  The start and every committed anchor are added. Dynamics are unbiased. Softmax only (`first_accept` with memory
  raises). The trial log gains `penalties`. Default `memory=None` leaves the driver unchanged. The counts are
  written to `<checkpoint>.memory.json` with every checkpoint and restored on resume (without that file they are
  rebuilt approximately from the saved frames, with a warning). Tests: `tests/test_selection_memory.py`. Background and the molecular test: phaseX/TS3, phaseX/TS6.

### Changed
- **`search/rrt.py`: RRT-Connect after a stress test** (27 Nov 2026; Mueller-Brown surface at kT = 1 with 22 kT
  barriers, and F- + NH2Cl on PM6). The join of the two trees is now tested in the full configuration (`x_fn`, e.g.
  the new `pair_distances`, a dRMSD) with an optional energy test on the interpolated structures (`energy_fn`,
  `join_barrier`, `interp_fn`, `kabsch_line`); with a 1-D CV the old CV-distance join linked the trees across a ridge
  in 12 to 15 of 16 runs. Every new node is tested against the whole other tree. `connect_tol` defaults to the
  measured displacement of one extension (was 0.3). CONNECT continues from its best node with patience 1 (was the
  last node, patience 5: 2.6 times the force calls). The limit is a force-call budget `max_calls` (default
  300 000; `max_iter` optional) and the result reports `calls`, `join_gap`, `join_barrier`, `connect_tol`,
  `rejected_joins`, `join_index` and both trees. Default `n_expand` 2 (was 8). The two trees draw from independent
  random streams (the second used `seed + 1`). New: `min_node_dist`, `suggest_tau1`, and the target rules
  `target_mode="local"` and `partner_bias` (`RRT.pick`). **Behaviour changes for existing callers:** the single-tree `RRT` also defaults to `n_expand` 2 (was 8); an
  unchanged `rrt_connect` call that does not join now runs to 300 000 force calls (was 200 iterations), so set
  `max_calls` for expensive engines; `connect_tol` is a join-space tolerance tested on every node; `RRT.build` uses
  `RRT.pick`, so `target_mode` and `partner_bias` apply there too. **Results for a given seed differ from earlier versions**,
  and `rrt_connect` without `x_fn` now warns. Tests: 18 in `tests/test_rrt.py`.
### Changed
- **Behaviour changes from the seeding/refinement review fixes** (results are not
  comparable across this change):
  - With `reproducible=True`, no engine seed and a user-seeded primary integrator,
    clones are now randomly seeded (they were integrator seed + i).
  - Seeded CLI runs get different thermostat streams than before (Context seeds are now
    `SeedSequence`-derived).
  - Refinement runs that set `max_walker_evals` / `max_total_evals` give different
    consensus paths, because truncated walkers are now dropped.
  - Refinement: when every walker of an iteration is truncated the iteration is not
    counted and the loop stops (`n_iterations_run == len(path_history) - 1`);
    `budget_hit` is set only when the cap came from the `max_total_evals` share, not
    from `max_walker_evals`.
- Deferred: F5 (throttling the flush cost) is not part of this change.

### Fixed
- **Fixes ported from `feat/foldswitch-search`**, applied on the merged `qmmm` + `main` code:
  - Native trajectories (`.dcd`/`.xtc`) record the real triclinic unit cell instead of an orthorhombic `box_lengths`
    + 90/90/90 cell; `read_topology_info` also returns `box_vectors` (`6a333d6`). The Amber prmtop reader no longer
    drops `beta` from `BOX_DIMENSIONS` (truncated octahedra get `box_vectors`), and `unitcell_dimensions` rejects
    zero-volume or non-finite cells (falls back to `box_lengths`) and uses `core.box.lengths_angles`.
  - RRT expansion quarantines non-finite values (re-implemented on the reworked `search/rrt.py`). Swarm trials whose
    CV is NaN/Inf are released and excluded before the softmax selection. A `tau2` runner whose CV, `x_fn` vector or
    coordinates are non-finite is released and never stored, so NaN cannot reach the nearest-neighbour arrays.
    `extend()` then returns `None` (force calls still counted, no step recorded); `connect()`, `build()` and
    `rrt_connect()` treat that as a stall or skipped iteration. A `RuntimeError` is raised only after
    `max_consecutive_diverged` (default 10, `None` = never) such expansions in a row. Counts are in
    `RRTResult.n_diverged`. Handles are released exactly once on the normal and quarantine paths and when `cv_fn` or the runner raises; with a real parallel executor, sibling segments already finished inside `executor.map` may not be released if another worker raises.
    `tau2` is charged only when the runner actually runs. A non-finite tree root raises `ValueError` and releases
    its handle (`rrt_connect` also releases the start root if the goal root is rejected).
  - Amber box handling: the restart (`rst7`) box overrides the stale solvation-time prmtop box, including its angles;
    `alpha = gamma = beta` is applied only to truncated octahedra (`IFBOX == 2`), other cells keep `box_vectors =
    None` unless the restart supplies angles. `POINTERS` is parsed as fixed-width `10I8` fields.
- **Seeding and robustness review fixes.** The OpenMM CLI now seeds the primary
  Langevin integrator (`build_simulation(seed=...)`) when `reproducible_md` is on and a
  seed is given, so a one-worker run is reproducible. Every Context seed (primary and
  clones) is `SeedSequence([seed, index])`-derived (`derive_context_seed`), so replicas
  with consecutive seeds no longer share thermostat streams; `reproducible=True` without
  a seed leaves clones randomly seeded. The final trajectory/metrics writes in the
  OpenMM/AMBER/GROMACS CLIs are atomic (temp + rename) like the periodic flush. The
  stop-signal handler returns at once on a repeated signal (no reentrant `Event.set`).
  Path refinement: the resolved NN backend is stored in `RefinementResult.metadata`;
  `PathGennieIterativeLearner(backend=...)`; walkers stopped by `max_walker_evals` or a
  budget share are dropped from the consensus and counted in `n_walkers_truncated`; the
  worker pool is terminated on exceptions/KeyboardInterrupt. Docs note that stop/resume
  and the final frame produce off-grid frames.
- **Output is no longer written only at the end** (PG-021). The shared driver calls a
  backend flush hook every `pathgennie.flush_freq` cycles (default: `checkpoint_freq`,
  else 100; at most once per `flush_interval_s`, default 900 s, because each flush
  rewrites all frames, O(frames)) and on interruption: restart file first, then
  `metrics.csv`, then the trajectory, atomically, for the OpenMM, AMBER and GROMACS
  backends. Every finalize step is best effort (a failure only warns and never skips the
  others or fails a successful run); the HDF5 checkpoint and cycle log are closed on
  every exit path. A run killed at walltime now leaves its frames and metrics.
- **Clean stop at walltime**: the driver installs no signal handlers. It exposes
  `request_stop()` / a `stop_event` checked between cycles; the run finishes the current
  cycle and finalizes normally. The `pg_*` CLIs install a handler only when
  `pathgennie.stop_signal` is set (e.g. `USR1` with `#SBATCH --signal=B:USR1@600`), leave
  a pre-existing handler alone, and exit with `128+signum` after writing the outputs.
- The committed anchor is no longer released before `anchor` is reassigned (an error in
  that window left a dangling handle).
- **The final state is no longer lost** (PG-022). The last structure is always saved
  as a frame (previously skipped when `max_cycle` was not a multiple of `save_freq`),
  and a restart file (`restart.xml` / `restart.rst7` / `restart.gro`, see
  `output.restart`) records the final anchor with velocities and box. GROMACS removes a
  stale `restart.cpt` when the current anchor has none.

### Changed
- Consequences of the always-saved final frame: when `max_cycle` (or convergence/stop) is
  not a save cycle the last frame is an **extra trailing frame**, so frame spacing is
  uneven at the end and the frame index no longer maps to `cycle // save_freq` for the
  last frame; with `collect_seeds` there is one extra seed, aligned with that frame.
  With `save_subframes` the final frame is not added again when already saved.
- The verbose per-cycle print (`verbosity`) no longer depends on `save_at`.

### Added
- `pathgennie.restart_from` (OpenMM): start a run from a previous run's XML restart
  State, preserving positions, velocities and box (refused if it is this run's own restart
  output; `distance_from_start` is then measured from the restart state).
  `pathgennie.save_at: start|end|final` (default `start` = cycles 0, N, 2N, ...; `end` = N-1, 2N-1, ... the end of each block of N, matching patched group builds; `final` = only the final frame; the final frame is never duplicated); `flush_freq`/`flush_interval_s`
  control flushing.
- **Optional cost controls for `PathRefiner.refine`** (PG-001), all off by default:
  `max_total_evals` (stop cleanly, return the best path so far, `budget_hit=True`),
  `max_walker_evals` (per-walker cap) and `stall_steps`/`stall_tol` (drop walkers
  whose progress `s` along the current path has not improved by `stall_tol` within that
  many force evaluations, discarded trial segments included). Evaluations are MD steps, counted by `OpenMMEngine.steps_run`, and
  are exposed as `RefinementResult.n_evals` / `n_walkers_stalled`. Caps are not
  overshot by the built-in walker; an injected sampler may overshoot (it can only be
  stopped between walkers) and should return `(traj, n_evals)` to be charged accurately.
- **Serial trial scheme** (`pathgennie.scheme: serial`). The probe-until-accepted
  cycle of the original PathGennie (0.0.0) is back as an option next to the default
  parallel swarm: samplers are run from the anchor until one beats the record (best
  committed metric so far; or the anchor with `serial.accept: anchor`), and that one
  is committed. No softmax/`sigma`; the number of probes per cycle is logged as an
  observable. `serial.max_try` censors a cycle (`on_max_try: best | stay`);
  `serial.batch_size` runs probes concurrently with first-success-in-index-order
  acceptance, which is statistically identical to a one-at-a-time loop, and derived
  per-probe seeds make a seeded run independent of the batch size. Unlike 0.0.0, a
  censored cycle is flagged, and probes that are not kept are released each batch.
- **Streaming cycle/trial log** (top-level `log:` block, `core/cyclelog.py`):
  `cycles.csv` (one row per cycle) and `trials.csv` (one row per evaluated trial,
  variable count per cycle) grow while the run proceeds; user observables add
  columns. Works for both schemes and all three backends.
- **`pathgennie.reproducible_md`** (OpenMM). With `seed` set, each pooled (cloned)
  Context gets a deterministic thermostat seed once, at construction. Nothing is
  rebuilt or reinitialised per segment.

### Fixed
- **Path refinement no longer requires torch** (PG-004). `pathrefinement.ensemblerefiner`
  imports torch lazily (only when `EnsemblePathRefinerFast` is built) and a pure-NumPy
  twin, `EnsemblePathRefinerNumpy` (same model and loss, hand-written Adam/backprop),
  is selected by `PathRefinementConfig.nn_backend = "auto" | "numpy" | "torch"`
  (`auto`: torch if `import torch` succeeds, else NumPy; use `nn_backend="numpy"` when
  torch would crash the process, e.g. PLUMED + libtorch). `make_ensemble_refiner()` is the factory.
- **Seeded OpenMM runs no longer rebuild the Context per trial** (PG-007). The
  per-segment `Context.reinitialize` made seeded runs ~10x slower than unseeded ones
  and did not actually re-seed the thermostat (the checkpoint restores the RNG
  stream). Per-trial randomness now comes from the seeded velocity draw; thermostat
  noise is reproducible with a single worker (see `backends/openmm/engine.py`).
- Subframe replay used the chosen trial's position among the *surviving* trials as
  its seed index, so after a quarantined trial the replayed segment could be a
  different trial's. Trials now carry their own seed index.

## [2.0.0] - 2026-08-02

### Added
- **Examples are now documented.** There was no `examples/README.md` at all, 9 of 11
  examples had no README, and `toy_langevin` — the only case that needs no MD engine —
  was referenced in **zero** documentation files. Added an index with a comparison table,
  a README per example system, and a pointer from the quickstart tutorial. The toy case is
  now the stated entry point: measured **6.9 s, converging at cycle 4**, exercising the
  same driver, checkpointing and output path as every real backend.

- **`environment.yml` was missing two core dependencies.** `h5py` and `pydantic` are
  unconditional imports, so a conda environment built from that file could not
  `import pathgennie`. Flagged in the first internal review and never closed until now.
  The file also now states which entries are optional-backend extras rather than core.
- **The wheel shipped 101 KB of example scripts.** setuptools' pyproject backend defaults
  `namespaces = true`, so `pathrefinement/examples/` — which has no `__init__.py` — was
  packaged as a namespace package and installed into users' `site-packages`, including
  `verify_mathematical_correctness.py`. Nothing in the library or the suite imports it.
  Now excluded; the wheel drops from 476 KB to 372 KB unpacked and installs
  `pathgennie` and `pathrefinement` only, verified from a clean venv outside the source tree.

### Removed
- `gen_notebook.py` — it generated `benchmarks/RRT_Muller_Brown.ipynb`, which is kept. The
  generator also imports `nbformat`, absent from the project environment, so it could not
  have run as shipped.
- `examples/OAMe-G2/gromacs/PLUMED.OUT` — a 17.5 KB PLUMED run log referenced by nothing.
- Notebook execution counters and per-cell metadata cleared for reproducible diffs. All
  embedded result images are **kept** — they are the demonstrated results, not noise.

### Changed
- **BREAKING (packaging): OpenMM is now the `[openmm]` extra, not a core dependency.**
  `pip install pathgennie` forced a large conda-forge package on AMBER/GROMACS-only
  users (`docs/HPC_REVIEW.md`, `[OPEN, Med]`). OpenMM users now need
  `pip install 'pathgennie[openmm]'`. The CLI already dispatched the backend lazily, so
  only `pathgennie openmm` is affected — and a guard placed *before* the real imports
  raises a message naming the install command instead of a bare
  `No module named 'openmm'`. Verified that the core package, CLI, driver and both the
  AMBER and GROMACS backends import with OpenMM absent.
- **Duplicate `utils/` tree removed.** Root `utils/` and `pathgennie/utils/` both held
  `ligconfgen.py` and `ligcvgen.py`, and the two copies had **drifted** — the package
  copy received a `scipy.spatial.KDTree` optimisation the root copy never did. Root
  `utils/` was not packaged (`pyproject.toml` includes only `pathgennie*`/`pathrefinement*`)
  and nothing imported it, so editing the wrong copy silently did nothing. Its one piece
  of unique functionality, `pathcluster.py` (DTW path clustering), moved into
  `pathgennie/utils/`. Its `pcagen.py` was **not** moved: the built-in `pathgennie pcagen`
  subcommand already exposes exactly the same options, so keeping it would have
  reintroduced the duplication being removed. It remains in git history.
- `dtaidistance` added to the `[analysis]` extra — `pathcluster` imports it and it was
  declared nowhere, so that module could not run as shipped. Its imports are guarded the
  same way as `pcagen`'s.

### Removed
- A test asserting that global-RNG draws in a forked pool duplicate. It passes in
  isolation and the mechanism reproduces reliably (12 tasks on 4 workers → 4–5 distinct
  results), but it failed inside the full suite: it depends on CPython/numpy fork
  semantics and on execution order, not on PathGennie code. The measured evidence stays
  in the module docstring.

### Fixed
- **Forked conformer workers all drew the same random poses (`ligconfgen`).**
  `generate_single_conformer` used the global `np.random` and is submitted to a
  `ProcessPoolExecutor`, whose workers are forked once and so inherit a single copy of
  the parent RNG state: the first task on each of W workers returned an identical pose,
  then the second, and so on. Measured with the same machinery — **12 tasks on 4 workers
  gave 3 distinct results**. The output was *not* corrupted, because `_is_unique` rejects
  the copies on RMSD; the damage was throughput and silent under-delivery. Only 1 attempt
  in W did useful work, `n_workers` defaults to `multiprocessing.cpu_count()`, and the
  loop stops after `num_conformations * max_attempts_factor` attempts — so on a 48-core
  node the budget was exhausted having produced roughly a fifth of the requested
  ensemble, reported only as "Finished with N conformations." Each attempt now receives
  its own seed spawned from a `SeedSequence`; seeding per *worker* would merely move the
  collision, since one worker handles many attempts. After the fix a 20-conformer request
  is satisfied 20/20 at both 4 and 8 workers. Note `seed` fixes the sequence of
  *proposals*, not the returned ensemble: futures are consumed with `FIRST_COMPLETED`, so
  arrival order — and hence which poses are accepted against the set built so far —
  still depends on worker timing. Covered by `tests/test_ligconfgen_worker_rng.py`, which
  also pins the underlying fork/RNG mechanism so the fix cannot be mistaken for cargo
  cult; mutation-verified.

### Fixed
- **`pathgennie pcagen` crashed with a bare `ModuleNotFoundError` on a clean install.**
  `pathgennie/utils/ligcvgen.py` imported scikit-learn, matplotlib and joblib at module
  level and **none of the three were declared** in `pyproject.toml` — not as core
  dependencies, not as an extra — while `pcagen` is listed in `pathgennie --help` and
  documented in `docs/pca-cv.md`. (The CLI already imported the module lazily, so only
  that subcommand broke, not every command.) All three are now the `[analysis]` extra,
  and the import site raises a message naming the missing package and
  `pip install 'pathgennie[analysis]'`. The three sit in **one** guard deliberately:
  `matplotlib` used to be imported *above* the sklearn check, so whichever package was
  missing first decided the message and a guard below it could never fire. Covered by
  `tests/test_pcagen_optional_deps.py`, which blocks each dependency in a subprocess and
  also asserts the core package still imports without them; mutation-verified.
  Closes the `[OPEN, Med]` item in `docs/HPC_REVIEW.md`. The guard names the missing
  package only when it is known — `ImportError.name` is `None` when a package exists but
  fails to import for another reason (a broken install, a missing shared library), and
  "missing: None" would send the user after the wrong problem.

### Changed
- **Documentation drift swept (C9).** Three files claimed the suite held "192 tests"
  (it holds 232 after this release's additions, and the figure had already been wrong
  as 96/69/47/90 in four places before that). Rather than update a number that has now
  drifted twice, the exact count is **removed** from prose — the sentences describe what
  the suite covers and which optional dependencies gate which tests. `docs/roadmap.md`
  described "the v0.2.0 codebase" and `docs/index.md` "the v0.2.0 architecture" while the
  package is 1.3.0; both now refer to the current codebase. `docs/hpc.md` still linked
  `github.com/yourusername/PathGennie`. The remaining `v0.2.0` mentions are deliberate
  feature provenance ("added in v0.2.0", "keys not listed keep their pre-v0.2.0
  behaviour") and are left alone.

### Fixed
- **The HPC harness could not run the example every template names as its default.**
  `tests/hpc/run_example.py` staged a case with `shutil.copytree(example, work)` — the
  backend directory only — but `examples/alanine_dipeptide/{amber,gromacs}/projection.py`
  load their shared CV from a *sibling* directory via
  `Path(__file__).resolve().parents[1] / "common" / "phi_psi.py"`. Flattening the example
  into the scratch root put `projection.py` one level too high, so that resolved to
  `<scratch>/common/phi_psi.py`, which was never copied, and the run died with
  `FileNotFoundError`. Since all four templates default to
  `PG_EXAMPLE=examples/alanine_dipeptide/<backend>`, **their default configuration could
  never work.** It stayed hidden because the templates masked the failure and exited 0
  regardless (fixed in the same release) — the run died, the job printed "Done", and the
  exit code said success. The example is now staged under its own name with the siblings
  it can reference at the same relative depth. Covered by
  `tests/test_hpc_run_example_staging.py`; mutation-verified.

### Verified
- **GROMACS multi-GPU actually spreads work across physical GPUs.** Previously only
  `resolve_cuda_visible_device` was unit-tested; nothing confirmed a real two-GPU run used
  two cards, and the failure mode is silent (every worker lands on one GPU, the run still
  completes, at half throughput). Measured on 2 x A100-80GB with GROMACS 2024.3 (CUDA):
  `devices=[0,1]`, `workers_per_device=2`, `nvidia-smi` compute-app polling reports
  processes on **both** physical GPUs, run returncode 0.

### Fixed
- **`we` (wepath) never computed a rate constant in code.** Each iteration was logged as
  `flux_rate = flux_this_iter #/ TAU if TAU > 0 else 0` — the division by tau commented
  out — while `TAU = self.dt * self.n_steps_per_tau` sat in `WESS.run()` as a **dead
  local**, assigned once and never referenced. So `flux_history` held per-iteration
  *fluxes* (dimensionless probability) under the name `flux_rate`, and the rate constant
  was reconstructed by hand afterwards together with the choice of averaging window —
  the "inspection-based window" objection raised against the pathway-kinetics work.
  `tau` is now stored on the object (so a reported rate is reproducible instead of
  depending on remembering `dt x n_steps_per_tau`, a value that has already been
  ambiguous once here, and every rate scales as 1/tau); `flux_history` keeps the raw
  flux; `rate_history` carries `flux / tau`; and `rate_estimate(burn_in=0.5)` returns the
  steady-state rate with its standard error, the window actually used, and a
  `steady_state` flag comparing the two halves of that window. `burn_in` takes a fraction
  or a count, matching `WeightedEnsembleStage`. A missing `tau` yields NaN rather than a
  flux mislabelled as a rate. Covered by `tests/test_we_rate_estimator.py`;
  mutation-verified (all 10 fail against the shipped code).

### Added
- **CI lane that installs OpenMM and MDAnalysis (`test-md`).** 11 tests were guarded
  by `pytest.importorskip` and no lane installed either dependency, so they skipped in
  **every** CI run while the suite reported green: all 5 of `test_openmm_engine.py`
  (the only coverage the in-process OpenMM engine has), the OpenMM cases in
  `test_sampler_multi_engine.py` and `test_run_segment_return_contract.py`, and the 4
  MDAnalysis tests in `test_io.py` — MDAnalysis being a *declared hard dependency* that
  nothing installed. Both are pip-installable, so the lane needs no conda. It asserts
  the imports succeed, then runs the four files, then re-runs with `-rs` and **fails if
  anything still reports a dependency skip** — otherwise the lane could silently degrade
  back into the state it exists to prevent. (The `we`/`wepath` tests were checked and do
  *not* need a lane: `test_we_weight_conservation.py` puts `we/src` on `sys.path` itself.)

### Fixed
- **The HPC job templates reported success when the MD run had failed.** All four
  of `tests/hpc/{slurm_cpu.sbatch,slurm_gpu.sbatch,pbs_cpu.pbs,pbs_gpu.pbs}` ran the
  MD step as `python tests/hpc/run_example.py ... || echo "smoke run FAILED (...)"`.
  The `|| echo` *handles* the non-zero status, so `set -e` never fires, the script
  falls through to its closing `echo "### Done."` and the job exits **0**. A user
  submits the template to validate PathGennie on a new cluster, sees "Done", and
  concludes it works — when the one thing the script exists to prove did not happen.
  The missing-binary path had the same shape: no `gmx`/`pmemd.cuda` on `PATH` skipped
  the MD block entirely and still exited 0. All four now accumulate a `PG_STATUS`,
  report `### FAILED`, and `exit "$PG_STATUS"`; a missing MD binary is a failure
  unless `PG_ALLOW_NO_MD=1` is set explicitly. The self-check no longer aborts the
  script either, so one queued job returns the complete picture instead of only its
  first failure. Covered by `tests/test_hpc_templates.py`, which executes the real
  scripts with a stubbed `python` and asserts on exit codes; mutation-verified
  (8 of its 16 tests fail against the shipped templates).
- **AMBER restarts for periodic systems carried no box.** `write_rst7_coords`
  wrote coordinates only, so sander rejected the file outright —
  `peek_ewald_inpcrd: Box info not found in inpcrd`. `create_handle` builds
  restarts through that function, and the driver calls it when resuming from a
  checkpoint, as does the Weighted Ensemble stage when seeding walkers from raw
  frames: **both were broken for any solvated AMBER system.** Gas-phase runs were
  unaffected because `ntb=0` needs no box, which is why it survived an entire
  gas-phase campaign and surfaced only on the first solvated one.
  `write_rst7_coords` now takes an optional `box` (3 lengths, angles defaulting
  to 90°, or all 6 values), `read_rst7_box()` reads one back, `CoreAmberEngine`
  carries it, and `pg_amber.run` reads it from the initial restart. A periodic
  engine constructed without a box now warns rather than failing later inside
  sander. Covered by `tests/test_amber_restart_box.py`; mutation-verified.
- **A single failed trial no longer kills the whole run.** The swarm exists
  because short segments are unreliable — integrators go unstable, MD
  subprocesses get killed, scratch writes fail — and all three engines already
  raise `ValueError` from `get_coords` on non-finite coordinates. But the driver's
  trial loop had no guard, so one casualty out of `max_trial` propagated out of
  `executor.map` and ended the run, discarding every completed cycle of a
  multi-hour job. Failed trials are now quarantined (handles released) and the
  cycle selects from the survivors; a cycle in which *nothing* survives still
  raises, since that indicates a systematic problem rather than an unlucky
  segment. The τ2 runner gets the same treatment, falling back to the chosen
  sampler — the state `reject_worse_tau2` already keeps. The number of
  quarantined trials is always reported, not gated on verbosity, because silently
  dropping trials would change the effective swarm size without the user knowing.
  Covered by `tests/test_driver_trial_quarantine.py`; mutation-verified.
- **Checkpoints are written through the writer thread's own file handle.**
  `save_checkpoint` opened the HDF5 file a second time while the writer thread
  still had it open. That is not a supported pattern — it worked only because
  HDF5 caches file identifiers within a process, an implementation detail rather
  than a guarantee, and the sort of thing that breaks under a different HDF5
  build or with file locking enabled. The write is now queued behind pending
  appends and performed by the writer thread, which also makes the recorded
  `n_frames` exact for free: the queue is FIFO, so every frame appended before
  the checkpoint is on disk when it is written. The file is flushed afterwards —
  a checkpoint still sitting in a buffer does not survive the crash it exists to
  survive. Covered by `tests/test_storage_single_handle.py`.
- **`run_segment` broke its own return contract on the subprocess backends.** The
  `Engine` protocol states that when `save_subframes` is True the return "changes
  to `(Handle, subframes)`", and the driver unpacks unconditionally. AMBER and
  GROMACS returned that tuple only when the trajectory file *existed*, falling
  through to a bare handle otherwise — and a handle there is a file path, so the
  unpack raises `ValueError` and kills the run. The trigger is mundane: a
  `subframe_stride` longer than the segment leaves the MD engine with nothing to
  write, so it may not create the file at all. Both backends now always return the
  tuple, with a correctly shaped `(0, n_atoms, 3)` empty block that stays
  concatenable with real ones. The toy and OpenMM engines were already correct.
  The protocol docstring now also records that engines may differ on the tail —
  OpenMM steps in `min(stride, remaining)` chunks and captures the segment end,
  the toy engine's strict modulo captures nothing — so callers must not rely on an
  exact frame count. Covered by `tests/test_run_segment_return_contract.py`;
  mutation-verified.
- **Resuming from a checkpoint duplicated trajectory frames.** Frames stream every
  `save_freq` cycles but checkpoints are written only every `checkpoint_freq`
  cycles, so a crash between two checkpoints — the case checkpointing exists for —
  leaves frames on disk for cycles *after* the last checkpoint. The driver loaded
  the whole stored trajectory and then re-ran from `checkpoint_cycle + 1`, so
  those cycles were both loaded and regenerated. The extra frames come from a
  discarded branch, so they are wrong rather than merely redundant. Nothing on
  disk identified where to cut — frames carry no cycle index — so `save_checkpoint`
  now records `n_frames`, and `load_checkpoint` truncates both the returned arrays
  and the file (otherwise the resumed run appends after the stale rows and the
  next resume repeats the problem). Checkpoints written before this attribute
  existed still load, with the previous behaviour. Covered by
  `tests/test_checkpoint_resume_frames.py` plus an end-to-end kill-and-resume
  check that asserts the resumed **trajectory** is identical to an uninterrupted
  run, not merely the same length; mutation-verified.
- **Weighted Ensemble could release an engine handle still in use.** The stage
  compared handles with `is not`, while `driver.py` documents the opposite rule:
  compare by value, because handles may be plain ints (CPython caches only
  -5..256) or file paths that have been re-derived or round-tripped through an
  executor. An engine returning an *equal* handle — the same value as a distinct
  object — therefore had its handle released while the walker still pointed at
  it. AMBER and GROMACS handles are file paths, so the released artefact is a
  file on disk. Covered by `tests/test_we_handle_identity.py`; mutation-verified
  (restoring `is not` fails 3 of its 4 tests).
- **A dead HDF5 writer hung the run instead of reporting.** `save_checkpoint`
  called `self._queue.join()` and only then checked for a writer error.
  `Queue.join()` waits for `task_done()` on every queued item, and the writer
  thread calls that only for items it has *popped* — so if it died with a backlog
  (failed file open, full disk) the join blocked forever. A reportable error
  became a silent hang, at exactly the moment checkpointing exists to protect a
  long run. Draining now polls for writer liveness and surfaces the error, naming
  how many writes will never be flushed. Covered by
  `tests/test_storage_checkpoint_deadlock.py`; mutation-verified — restoring the
  bare `join()` makes the test suite hang, which is the defect itself.
- **Weighted Ensemble free energies and rates included the startup transient.**
  Bin occupancy was averaged from iteration 0, so the relaxation away from the
  seeded initial distribution was mixed into the estimate. Seeding is commonly
  one walker per bin — a *uniform* distribution, maximally unlike the Boltzmann
  one being estimated — so this flattened profiles and biased barriers low. Only
  the *total* weight was traced, so it could not be corrected after the fact
  either. `WeightedEnsembleStage` gains `burn_in` (an `int` count or a `float`
  fraction of the run; default `0` preserves the old behaviour) applied to both
  the free energy and the rate, and now records per-iteration, per-bin occupancy
  in `metadata["bin_weight_trace"]` plus `metadata["flux_trace"]` — so a burn-in
  can be chosen, and convergence checked by comparing windows, without re-running.
  Covered by `tests/test_we_burn_in.py`; mutation-verified (neutralising the
  burn-in makes 4 of its 8 tests fail).
- **Weighted Ensemble on AMBER died on its first segment.** `create_handle`
  writes an rst7 containing coordinates only — no velocity block — but the WE
  stage seeds walkers from raw frames through exactly that call and defaults to
  `continue_velocities=True`, which makes the engine ask `sander` to restart with
  `irest=1, ntx=5`. `sander` aborts with "I could not find enough velocities",
  surfacing only as a generic non-zero exit. `run_segment` now detects a
  coordinates-only restart and generates Maxwell-Boltzmann velocities instead,
  warning once per engine. New `rst7_has_velocities()` implements the check
  (box-line aware, so a trailing box on a small system is not mistaken for
  velocities). The GROMACS backend was unaffected — it passes `-t <cpt>` only
  when the checkpoint exists. Found by running the full QM/MM workflow end to
  end; covered by `tests/test_amber_restart_velocities.py`.
  `write_rst7_coords`'s docstring also claimed velocities were "set to zero"
  when in fact no velocity block is written at all.
- **Every re-run of the AMBER and GROMACS backends crashed (release-blocking).**
  `pg_amber.run` and `pg_gmx.run` import `shutil` at module scope and then again
  *inside* the function, which made `shutil` a function-local name for the whole
  body — so the earlier `shutil.rmtree(scratch_dir)` raised
  `UnboundLocalError: cannot access local variable 'shutil'` whenever a scratch
  directory already existed. The first run into a clean directory worked, so this
  only bit on a second run, a resume, or a restart after a crash — precisely the
  case checkpoint/restart exists to serve. These entrypoints had no test coverage;
  `tests/test_backend_rerun.py` now covers the re-run path for both backends.
- **Mass-weighted collective variables silently became unweighted centroids.**
  A `.gro`/`.pdb` metadata file carries no masses, so `read_gro_topology_info` /
  `read_pdb_topology_info` filled in `np.ones(...)`, and `enrich_args` injected
  those into the user's CV whenever `group_a_resname`/`group_b_resname` were set.
  A centre-of-mass CV therefore degraded to an arithmetic centroid with no error
  and no warning (measured: 3.5193 Å vs a true 3.7278 Å on the OAMe-G2 host–guest
  COM–COM distance — a 5.6 % systematic bias). AMBER was unaffected because
  `parse_prmtop` reads the real `%FLAG MASS`. New
  `read_masses_from_topology()` recovers real masses from the topology (ParmEd,
  then MDAnalysis); the GROMACS and OpenMM backends use it, and `enrich_args` now
  **raises** rather than passing placeholder masses to a mass-weighted CV.
- **Weighted Ensemble destroyed probability weight.**
  `redistribute_excess_weight` stripped each walker's excess above `cap` *before*
  checking that a recipient existed, so when every walker was above the cap the
  excess was discarded (measured: 1.0 → 0.3, a 70 % loss). WE is unbiased only
  because resampling conserves total weight — a rate constant is a sum of walker
  weights — and there is no per-iteration renormalisation to mask the loss. The
  routine now classifies donors/recipients before mutating anything, and declines
  to act (with a message) when the cap is mathematically unsatisfiable.
- **A seeded run is now reproducible on a stochastic integrator.**
  `OpenMMEngine.run_segment` set the per-segment seed on an already-built `Context`,
  where it has no effect — an integrator's RNG stream is created with the Context.
  Two alanine-dipeptide runs with an identical `seed` were measured diverging from
  the very first cycle. The engine now reinitialises the Context (preserving state)
  after re-seeding; the same twin-run test then produces byte-identical metrics.
  Because `reinitialize()` costs real time per segment it is opt-in via
  `OpenMMEngine(reproducible=True)`, enabled automatically when the case supplies a
  `seed`. Unseeded runs are unaffected. This also makes `save_subframes` faithful:
  the replayed segment now reproduces the one that was actually selected.
- **Progress metrics respect CV periodicity.** `EscapeMetric`/`TargetMetric` scored
  with a plain Euclidean norm, which is wrong for dihedral CVs: a (phi, psi) pair
  straddling the +-180 deg branch cut was scored 345.2 when the true angular distance
  was 34.3, a 10x inflation that rewarded the sampler for crossing the cut. Declare
  per-component periods with the new `projection.periodic` key; omitting it preserves
  the previous behaviour, so distance and PCA CVs are unaffected.

### Changed
- **Release consolidation.** `ROADMAP.md` claimed v0.2.0 while the package is
  1.3.0; `mkdocs.yml` still carried `yourusername` placeholders in `site_url`
  and `repo_url`, so the published docs pointed at a non-existent site; and four
  documents quoted four different test counts (96 / 47 / 69 / 90) against an
  actual 192.
- **`test_overwrite_check_logic` replaced.** It rebuilt the overwrite condition
  inline and then raised `FileExistsError` *itself* inside `pytest.raises`, so it
  exercised none of the production code and would have passed with the feature
  deleted. It now drives `pg_amber.run` against a case complete enough to reach
  the guard, plus a companion asserting `overwrite: true` gets past it.
  Mutation-verified: deleting the guard now fails the test.
- **`escape_metric` is honoured by all three backends and shares one default.**
  OpenMM previously hardcoded `distance_from_start` while AMBER and GROMACS
  defaulted to the legacy `cv0`, so an identical `input.yaml` optimised a
  different quantity depending on the engine. The shared default is now
  `DEFAULT_ESCAPE_METRIC = "distance_from_start"`, the objective the method is
  published with. **This changes AMBER/GROMACS behaviour** — set
  `escape_metric: cv0` explicitly to restore the previous default. The dead
  `escape_direction` argument was removed from `PathGennieMD`.
- **Weighted Ensemble resampling is reproducible.** `Resampler` and the survivor
  scheme drew from NumPy's *global* RNG, so a WE run could not be reproduced even
  from identical inputs. Both now use a dedicated `Generator` seeded from a new
  `seed` config key; omitting it preserves the previous non-deterministic
  behaviour.
- **SPIB on-the-fly CV** caches features incrementally (was re-featurizing the
  whole buffer each refresh, ~O(N²)) with an optional bounded sliding window.
- **`we/examples/1opj` scripts** no longer enable walker cleaning by default. The
  published results were produced *without* it (it was added later to debug a poor
  initial reference path), so the committed scripts ran a different algorithm from
  the one behind the paper.

### Added
- **Engine-agnostic path refinement** (`pathrefinement.samplers.EngineSampler`).
  `PathRefiner`'s exploration step was hard-wired to an OpenMM walker, which
  excluded the two backends that need refinement most: AMBER — the only backend
  that can run a QM Hamiltonian, so QM/MM refinement was impossible — and
  GROMACS. `PathRefiner` now accepts an injected `sampler`, and `EngineSampler`
  implements that contract on the core `Engine` protocol, driving the walker in
  target mode on the path progress coordinate `s`. Anything satisfying the
  protocol works; `tests/test_sampler_multi_engine.py` exercises the toy engine,
  a bare stub, OpenMM, and protocol conformance for AMBER and GROMACS.
  `examples/path_refinement_engines/refine_with_engine.py` runs identical
  refinement code against all four backends.
- **Independent NEB reference stage** (`examples/qmmm_reactive_sn2/amber/5_neb_reference.py`):
  relaxes a nudged elastic band at the *same* level of theory as the sampling, then
  optionally re-scores the relaxed geometries at DFT via QUICK. On the shipped
  S<sub>N</sub>2 case it reproduces a 3.56 kcal/mol DFTB3 barrier with the TS
  geometry matching an independent symmetric-stretch scan to 0.0007 A, and an
  8.23 kcal/mol B3LYP/6-31+G* barrier on the same geometries, in ~2 minutes. It
  also quantifies the refined PathCV against the NEB path in the CV plane
  (0.044 A mean, versus 0.059 A for the unrefined seed consensus), which is the
  workflow's end-to-end check.
- **Complete reactive QM/MM workflow** (`examples/qmmm_reactive_sn2/amber`, plus
  `docs/qmmm-workflow.md`): bond-breaking/forming path discovery → refinement
  into a PathCV → free energy along `s` by Weighted Ensemble → 2-D mechanism
  plot, all at one level of theory. Documents the measured QM-method tradeoff
  (DFTB3 at 20 ms/step for sampling; *ab initio* reserved for single points,
  because its ~8 s process launch is paid per swarm segment), why reactive
  barriers need *shorter* swarm segments than conformational ones, and the
  validation checks worth running (an independent TS reference at the same level
  of theory; a geometric mechanism signature such as Walden inversion).
- **Guidance on convergence criteria** (`docs/configuration.md`,
  `docs/qmmm-workflow.md`). A convergence function written as a difference of
  distances is satisfied by one distance growing alone and does not require the
  product bond to form. On a tertiary substitution test every seed reported
  `Converged` while none produced the product. Drive on a progress CV; stop on a
  product-specific condition. Several shipped example configs use the
  distance-difference pattern and are safe only because the intended product is
  the sole route to a large CV value there.
- **Single-GPU saturation (OpenMM).** `OpenMMEngine` backs a pool of concurrent
  Contexts on one card; `workers_per_device` (an int, or `auto` sized from cores
  and free GPU memory) runs that many swarm walkers at once instead of serially.
- **Downstream Weighted Ensemble parallelism.** The backend device pool is
  forwarded to the WE stage, so its walker propagation spreads across GPUs/cores.
- **Intra-segment frame capture** (`save_subframes`, `subframe_stride`): the
  committed τ1+τ2 segment is replayed to harvest intermediate frames, giving a
  continuous trajectory instead of one frame per `save_freq` cycles. On a
  stochastic integrator this is faithful only when the run is seeded (see the
  reproducibility fix above); the replay costs a second pass over the committed
  segment, so it roughly doubles the MD work per accepted cycle.
- **Checkpoint restart and output-overwrite protection** (`checkpoint_freq`,
  `checkpoint_path`, `overwrite`): a run resumes from the last checkpoint, and
  existing outputs are no longer silently clobbered.
- **Correct trajectory timestamps**: written frames carry real simulation times
  derived from the integrator timestep.

## [1.3.0] — 2026-07-07

Hardening + consolidation release. Unifies the feature branches (`devel`,
`pathcv`, the GPU-optimization branch, and `v2`) onto one line, makes the
HPC paths correct and runnable, and documents every major capability
(including **Path CVs** and **Path Refinement**). See `docs/HPC_REVIEW.md`
for the full code review, WESTPA comparison, and roadmap.

### Fixed
- **Config validation (release-blocking).** `pathgennie/utils/config.py` declared
  `tau1`/`tau2` while the backends read `tau1_steps`/`tau2_steps`, and used
  `extra="ignore"` — so every run crashed with `KeyError: 'tau1_steps'` and the
  `md`/`workdir`/`output` sections (and `devices`, `downstream`, `profile`, …)
  were silently dropped. Rewrote the schema with real field names, bounds/enum
  validation, and `extra="allow"`; added `tests/test_config.py`.
- **On-the-fly SPIB** crashed on cycle 0 (`SPIBProgress.project` missing the
  `cycle` argument the driver passes). Fixed.
- **Scheduler-aware GPU placement.** Engines overwrote `CUDA_VISIBLE_DEVICES`
  with absolute indices, colliding with other jobs on shared Slurm/PBS nodes.
  Added `resolve_cuda_visible_device()` mapping logical indices onto the
  allocation; wired into the AMBER/GROMACS engines and the `we` GPU worker.
- **Reproducibility under the device pool**: per-trial seeds are pre-drawn on the
  main thread (numpy's Generator is not thread-safe), so a seeded multi-GPU run
  matches serial.
- **Scratch/handle leak**: the per-trial cloned anchor is now released (driver and
  RRT), and handle release compares by value not identity.
- **HDF5 checkpoint** writer-thread errors are surfaced instead of silently
  dropping frames.
- **`import pathrefinement`** works on a base install (lazy torch/openmm imports);
  fixed a `NameError` in `pathiter`.
- Removed committed git merge-conflict markers from `README.md`; corrected stale
  example references.

### Added
- **CPU oversubscription guard** `pathgennie.cpu_threads_per_worker` (pins
  OMP/MKL threads and GROMACS `-ntomp` per worker).
- **Node-local scratch** `scratch_root` (or `$PATHGENNIE_SCRATCH`) redirects
  per-segment scratch to node-local disk (`$TMPDIR`); outputs stay in `workdir`.
- **CI** (`.github/workflows/tests.yml`): base lane + a torch lane that unskips
  the SPIB/CV tests, plus the HPC self-check.
- **FES validator**: `benchmarks/we_fes.py::run_validation` + a test asserting
  the toy Weighted Ensemble recovers the analytic free energy (`r > 0.85`).
- **HPC test suite** (`tests/hpc/`): PBS + Slurm submission scripts for CPU and
  GPU queues, a dependency-light self-check, a real-backend/multi-GPU runner, and
  a debugging guide for interpreting results.
- **Docs**: `docs/hpc.md` (Slurm/PBS scaling guide) and `docs/HPC_REVIEW.md`
  (review, WESTPA comparison, SOTA positioning, roadmap); full mkdocs nav.

### Documentation
- **Path CVs and Path Refinement are now fully documented**: `docs/path-cv.md`
  (Branduardi `s`/`z` path collective variables), `docs/path-refinement.md`
  (the ensemble principal-curve refiner and its numbered example pipeline), and
  `docs/pca-cv.md` (the `pcagen` artificial PCA distance-CV space). Added a
  `docs/tutorials/10-path-refinement.md` walkthrough and a README "Path CVs &
  Path Refinement" section. These merged-in features previously had code but no
  site documentation.

### Notes
- `devel` and `main` are reconciled to the same commit as of this release.

## [1.2.0] — 2026-06-29

This release consolidates the high-performance computing (HPC) parallel scaling features, asynchronous streaming checkpointing, and robust input validation with the newly merged **PathCV** (Path Collective Variables), **Path Refinement**, and standalone **Weighted Ensemble** (WE) frameworks.

### Added

**High-Performance Computing (HPC) & Scalability**
- **MPI & Dask parallel executors (`pathgennie/core/parallel.py`):** Added `MPIExecutor` and `DaskExecutor` to distribute swarm evaluations across cluster nodes. See [docs/tutorial.md](docs/tutorial.md#1-multi-node-parallelism-with-mpi-and-dask).
- **Asynchronous trajectory streaming (`pathgennie/core/storage.py`):** Added `HDF5Storage` class utilizing a background thread to stream frames/metrics to HDF5 without keeping them in memory. See [docs/tutorial.md](docs/tutorial.md#2-asynchronous-hdf5-trajectory-streaming).
- **Robust input validation (`pathgennie/utils/config.py`):** Replaced manual parsing with a comprehensive Pydantic schema validation model (`PathGennieConfig` / `AppConfig`). See [docs/tutorial.md](docs/tutorial.md#3-robust-input-validation).

**Path Collective Variables & Path Refinement**
- **Path Collective Variables (`pathrefinement/pathcv.py`):** Added a
  dimension-agnostic implementation of Branduardi *s*/*z* path CVs
  (Branduardi et al., *JCP* 126, 054103 (2007)) with log-sum-exp stabilisation,
  automatic λ selection, optional mass weighting, and an equidistance check —
  usable both as a progress CV and inside path refinement. See
  [docs/path-cv.md](docs/path-cv.md).
- **Path Refinement library (`pathrefinement/`):** Added an ensemble-based principal curve pathway refiner (`pathrefinement/refiner.py`), mathematical verification on the Müller-Brown potential, and tutorials. See [pathrefinement/README.md](pathrefinement/README.md) and [docs/path-refinement.md](docs/path-refinement.md).
- **Artificial PCA distance-CV space (`pathgennie/utils/ligcvgen.py`, `pcagen` CLI):**
  Added `LigPCGen` (with `ligconfgen.py`) to generate protein–ligand
  conformations, build a robust PCA distance-CV space, and pick the dimension of
  maximum separation — exposed as `pathgennie pcagen`. See [docs/pca-cv.md](docs/pca-cv.md).
- **Standalone Weighted Ensemble framework (`we/`):** Added the standalone Huber-Kim Weighted Ensemble resampler (`we/src/wepath/`) with examples for toy systems and the 1OPJ GPCR system. See [we/README.md](we/README.md).
- **Unified Command-line Interface (`pathgennie/cli/main.py`):** Exposed a unified command-line entrypoint `pathgennie` to drive runs and setup setups. See [docs/index.md](docs/index.md).
- **Conformation utilities (`pathgennie/utils/`):** Added `ligconfgen.py` and `ligcvgen.py` for ligand conformation generation and collective variable analysis.

**Enhanced OpenMM Driver Support**
- **Dynamic PCA dimension changes:** Added support to `PathGennieDriver` and progress metrics (`EscapeMetric` and `TargetMetric` in `pathgennie/core/progress.py`) to handle dimension reductions on the fly using NaN masking and implicit shape alignment.
- **Equilibration steps:** Added support to run equilibration steps prior to path generation (via `equilibration_steps` key under `md:` in `input.yaml`). See [README.md](README.md#4-md-parameters-md).
- **PLUMED integration:** Added support for PLUMED-based force fields via `plumed_file` parameter in OpenMM.
- **Custom system builders:** Added support to dynamically load custom OpenMM system maker functions via `system_file` config.
- **GROMACS files support:** Added GROMACS `.top`/`.itp`/`.gro` file parsing and coordinate loading support inside OpenMM runner.

### Changed
- Replaced `yaml.safe_load` config loading in all backends (AMBER, GROMACS, OpenMM) with Pydantic `load_config` validator to fail-fast on malformed parameters.
- Re-architected `PathGennieDriver` and `CallableProjection` to forward `cycle` index parameters to custom CV projection functions (enabling time/cycle-dependent CV spaces).

## [0.2.0] — 2026-06-15

This release re-architects PathGennie around a single, backend-independent core
so the adaptive-sampling cycle is implemented **once** instead of three times,
makes the swarm genuinely **multi-GPU**, and adds three new capability layers on
top: a data-driven CV (SPIB), goal-driven run profiles, and a path-informed
Weighted Ensemble stage. Existing `input.yaml` cases continue to run unchanged.

### Added

**Backend-independent core (`pathgennie/core/`).**
- `engine.py` — `Engine` protocol (`clone_anchor`, `run_segment`, `get_coords`,
  `release`) that every backend implements. A *handle* is an opaque token (a
  restart-file path or an in-process state-cache id).
- `selection.py` — single source of truth for the Boltzmann/softmax selection
  (`selection_probs`, `softmax_select`); degenerate (all-equal) batches fall back
  to a uniform draw, and the largest argument is shifted to 0 so `exp` cannot
  overflow.
- `progress.py` — `ProgressVariable` protocol plus the built-in `EscapeMetric`
  (maximise distance from start, or legacy `cv0`) and `TargetMetric` (minimise
  distance to a target CV).
- `driver.py` — `PathGennieDriver`, the one adaptive loop (swarm → select →
  runner → anchor update → convergence), parameterized by an engine, a progress
  variable, a convergence function, and a parallel executor.
- `parallel.py` — `ParallelExecutor` abstraction with `SerialExecutor` and
  `ThreadDevicePool` (round-robins trials across GPUs); `resolve_devices` helper.
- `toy.py` — pure-NumPy `ToyLangevinEngine` on the Wolfe–Quapp surface, so the
  *entire* driver runs in CI in seconds without an MD binary or GPU.
- `strategy.py` — goal-driven `RunProfile` presets (`discovery`, `sampling`),
  `resolve_profile`, and `check_learned_cv_segment_length`.

**True multi-GPU scalability.**
- Device-aware `CoreAmberEngine` (`backends/amber/engine.py`) and
  `CoreGromacsEngine` (`backends/gromacs/pg_gmx.py`): each segment exports
  `CUDA_VISIBLE_DEVICES` for its assigned GPU and uses an isolated per-device
  scratch subdirectory with unique file stems.
- OpenMM backend rewired onto the shared driver via an `OpenMMEngine`
  (`backends/openmm/engine.py`).
- New `pathgennie` config keys: `devices` (GPU index list),
  `workers_per_device`, and `seed`. Legacy `tau1_workers` is still honoured.
- `benchmarks/scaling.py` — device-pool scaling benchmark.

**Data-driven collective variables (`pathgennie/cv/`).**
- `features.py` (NumPy) — `pairwise_distances`, `contact_features`,
  `dihedral_features`, and a `Featurizer` with online standardization.
- `spib.py` (PyTorch, optional) — State Predictive Information Bottleneck: a
  learned CV with an *emergent* number of metastable states, exposed as the
  adaptive `SPIBProgress` progress variable that bootstraps from a coarse CV,
  buffers the path, retrains periodically, then steers with the learned latent.
- `PathGennieDriver` gained an optional per-cycle `observe()` hook so adaptive
  progress variables can retrain on the fly (no-op for static CVs).

**Non-linear path search (`pathgennie/search/`).**
- `rrt.py` — Rapidly-exploring Random Trees (`RRT`) and bidirectional
  `rrt_connect` over the swarm, for pathways the greedy metric cannot follow
  (backtracking, direction changes, orthogonal CVs). Reuses the `Engine`,
  `ParallelExecutor`, and `softmax_select`.
- `roadmap.py` — the conformational `Roadmap` graph (edges weighted by
  `-log(transition fraction)`) with `dijkstra_path` (minimum-free-energy path)
  and Yen's `k_shortest_paths` (competing parallel pathways) for all-pairs
  pathway extraction between metastable states.
- `core/policy.py` — the `ExplorerPolicy` protocol (`GreedyPolicy`) shared by the
  driver and the RRT searchers.

**Agentic controller (`pathgennie/agent/`).**
- `RuleBasedController` — adapts swarm size `N` and segment lengths
  `tau1`/`tau2` from the recent progress rate (escalate on stall, relax on
  progress), count-based frontier selection (anti-trapping), a CV-refresh
  schedule, and a plateau-based stop recommendation. Implements a `Controller`
  surface a future RL/LLM meta-controller can replace.

**Enhanced-sampling stages (`pathgennie/sampling/`).**
- `base.py` — the downstream contract: `PathEnsemble`, `SamplingResult`,
  `SamplingStage`, and `build_path_ensemble`.
- `weighted_ensemble.py` — path-informed `WeightedEnsembleStage` (Huber–Kim
  split/merge `resample`, `GridBinner`, `Walker`); reuses the `Engine` and
  device pool, with optional recycling for steady-state rate constants.
- `opes.py` — `OPESStage` with a **PLUMED interface** (`build_plumed_opes_input`
  generates an `OPES_METAD` input and drives a PLUMED-capable engine) plus a
  dependency-free, CI-verified OPES core (`OPESBias`, `OPESSimulation`) validated
  on the toy Wolfe–Quapp surface.
- `path_sampling.py` — OpenPathSampling (OPS) bridge: `PathSamplingStage` runs
  **TPS/TIS** on a PathGennie seed path (an alternative to WE for kinetics), plus
  dependency-free, CI-verified seed preparation (`CVRangeState`, `label_frames`,
  `extract_transition_path`, `tis_interfaces`, `prepare_ops_seed`). Needs the
  `pathsampling` extra (`openpathsampling`) and an OPS engine to run.
- `make_stage(name, **cfg)` factory keyed on the `downstream` name
  (`weighted_ensemble`, `opes`, `tps`, `tis`).
- `runner.py` — `run_downstream` glue that builds a `PathEnsemble` and runs the
  configured stage; wired into all three backends behind `pathgennie.downstream`.
- `driver.run(..., collect_seeds=True)` returns restartable seed handles aligned
  with the saved frames, so a run can hand a stage informed seeds.
- `benchmarks/we_fes.py` — validates the WE free-energy profile against the
  analytic Wolfe–Quapp marginal.

**Tests & docs.**
- New `tests/` suite (47 tests): selection, CVs/featurization, I/O round-trips,
  per-backend device dispatch, SPIB recovery, strategy profiles, full-driver
  smoke test on the toy engine, and the Weighted Ensemble stage.
- `docs/` manual and tutorials (this release).
- `pyproject.toml` optional extras: `dev` (pytest) and `ml` (torch).

### Changed
- The OpenMM/AMBER/GROMACS backends are now thin adapters (an `Engine`
  implementation + a `run()` config loader) that delegate to the core driver;
  the duplicated cycle/selection code was removed.
- Per-segment state handling restores periodic box vectors (OpenMM) and guards
  against non-finite coordinates (all backends).

### Fixed
- **Multi-GPU:** swarm trials no longer all contend for GPU 0 (the old
  `ThreadPoolExecutor` performed no device assignment).
- **Scratch races:** concurrent trials no longer write colliding filenames into a
  shared directory.
- **Reproducibility:** a single master `seed` drives both selection and
  per-segment seeds (selection previously used NumPy's global RNG).
- **Converged frame:** the final converged frame is always saved (the OpenMM loop
  could skip it when `cycle % save_freq != 0`).
- **Subprocess errors:** AMBER/GROMACS failures surface stdout/stderr with the
  failing command instead of an opaque traceback.

### Notes / environment caveats
- All new layers (RRT, roadmap, controller, WE, OPES, downstream wiring) are
  verified on the toy/synthetic systems in CI. The **real-MD** code paths
  (multi-GPU AMBER/GROMACS runs, and downstream stages launched from a real
  backend) cannot be executed in a CPU-only sandbox without `pmemd`/`gmx`, so
  they are exercised through the shared, tested helpers rather than a live run.
- **OPES on real MD requires PLUMED.** `OPESStage(mode="plumed")` generates the
  `OPES_METAD` input and calls `engine.run_plumed(...)`; the MD engines do not
  yet implement `run_plumed`, so a PLUMED-patched engine must be supplied. The
  OPES *algorithm* is verified via `OPESStage(mode="toy")` on an analytic
  potential. See `docs/opes.md`.

## [0.1.0]
- Initial PathGennie release: direction-guided adaptive sampling with separate
  OpenMM, AMBER, and GROMACS runners driven by per-case `input.yaml` files.

[2.0.0]: https://github.com/TeamSuman/PathGennie/compare/v1.3.0...v2.0.0
[1.3.0]: https://github.com/TeamSuman/PathGennie/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/TeamSuman/PathGennie/compare/v0.2.0...v1.2.0
[0.2.0]: https://github.com/TeamSuman/PathGennie/releases/tag/v0.2.0
[0.1.0]: https://github.com/TeamSuman/PathGennie/releases/tag/v0.1.0
