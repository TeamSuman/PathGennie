# Handoff: committor learning with PathGennie — cluster phase

**From:** the cloud development session (branch `ccr-54adcbf4-19djaj`, PathGennie repo)
**To:** a Claude Code agent running on the group's HPC cluster
**Status at handoff:** methods implemented and validated on a toy potential; on the
molecular test system (alanine dipeptide) nothing has passed a pre-registered gate yet.
The research question has been reframed accordingly (section 2). Read this whole file
before changing anything; then read `handoff/PREREGISTRATION.md`.

---

## 1. Background in one page

**PathGennie** (this repo) generates rare-event pathways without bias forces: each
cycle launches `N` short unbiased trajectories ("trials", tens of fs) from an anchor
with fresh Maxwell–Boltzmann velocities, scores their endpoints with a progress
metric on a collective variable (CV), selects one by softmax, extends it, and makes it
the new anchor. It is a fast hypothesis generator, and its efficiency depends on the
CV. **Trails-MD** (sister repo, same group) does coverage-driven adaptive sampling
with learned CVs and MSMs; it is not used in this phase.

**The committor** `q(x)` = probability of reaching product B before reactant A. It is
the ideal reaction coordinate; `q = 1/2` is the transition-state ensemble; rates follow
from it. Two 2026 preprints learn it with stochastic optimal control:
REACT (arXiv:2604.13213) and Pharos (arXiv:2611.26765, alanine dipeptide / chignolin /
Trp-cage / host–guest / HCN). They inject a learned control force `∇log q` into the
dynamics. Our original idea was to get the committor "for free" from PathGennie's
swarms — every trial is an unbiased continuation of its anchor, which is exactly what
the committor self-consistency relation `q(x) = E[q(X_τ) | X_0 = x]` needs — and to
steer with it by selection alone (no force, any MD engine).

**What we learned (details in section 4):** on molecular dynamics the short steering
swarms carry almost no committor information; learning needs trajectories run to
commitment, at which point the learning step is ordinary fitting of shooting outcomes
(as in AIMMD / Peters–Trout likelihood maximisation). Accuracy is then dominated by
**where the shooting points are**. Greedy PathGennie discovery runs, which push slowly
against the barrier along a fixed CV, put far more configurations in the transition
region than the "principled" committor-steered closed loop did.

## 2. The reframed question (accepted by the PI)

> **Is PathGennie a better generator of shooting points for committor learning than
> the alternatives, at equal MD cost?**

The paper's claim will be about *where to learn from*, not about a new loss. The
closed loop is one candidate generator among several, not the headline. Long-term
goals of the group (keep in mind, do not start yet): on-the-fly CV discovery, orthogonal
slow CVs, high-dimensional path refinement, rates; larger systems (CLN025, OAMe-G2,
QM/MM reactions); discovery without a known product state via Trails-MD states.

## 3. What exists (all on branch `ccr-54adcbf4-19djaj`)

| Path | What it is |
|---|---|
| `pathgennie/committor/basins.py` | `BasinPair`, `SphereBasin` (periodic-aware), `BoxBasin`, `CallableBasin`; labels -1/0/1 |
| `pathgennie/committor/records.py` | `SwarmRecorder` (driver hook `swarm_recorder=`; keeps **every** trial), `SwarmDataset` (HDF5), `run_swarms(..., check_every=)` selection-free swarms with stop-on-basin-entry; integrated steps in `recorder.attrs["md_steps"]` |
| `pathgennie/committor/shooting.py` | `shooting_committor` for any engine; binomial s.e.; `refresh_velocities=True` measures the velocity-refreshed chain |
| `pathgennie/committor/reference.py` | exact committor on a 2-D grid (toy validation) |
| `pathgennie/committor/train.py` | `train_committor` / `train_ensemble` (self-consistency loss, EMA target, warm start, `val_fraction` early stopping scored **only on fully committed held-out swarms**), `CommittorEnsemble`, `committor_scores` (reports overall and transition-region "TS" = reference q in (0.05, 0.95)) |
| `pathgennie/committor/progress.py` | `CommittorProgress`: log q (or log 1−q) as a PathGennie progress metric |
| `pathgennie/committor/loop.py` | `CommittorLoop`: bootstrap → rounds of q-steered episodes + learning swarms + refit |
| `pathgennie/core/driver.py` | new options `swarm_recorder=`, `selection="boltzmann"`; attribute `last_anchor` |
| `pathgennie/core/selection.py` | `boltzmann_probs` (unscaled `exp(metric/σ)`) |
| `benchmarks/committor_toy.py`, `benchmarks/committor_loop_toy.py` | toy milestones M0/M1 and M3 |
| `examples/committor_alanine_dipeptide/adp.py` | vacuum alanine dipeptide: system builder (CHARMM PSF+params, else bundled CHARMM36 **stand-in**), φ/ψ, basins (C7eq (−150°,170°) = A, C7ax (90°,−50°) = B, ±10° squares), 45 heavy-atom distances as features |
| `examples/committor_alanine_dipeptide/m2_study.py` | staged, resumable, multiprocess study: `discover`, `reference`, `enrich`, `swarms`, `stopped`, `refreshed`, `analyze` |
| `examples/committor_alanine_dipeptide/m3b_loop.py` | closed loop on alanine dipeptide, protocols v1/v2 |
| `examples/committor_alanine_dipeptide/data_charmm36/` | **development data** (CHARMM36 stand-in): discovery pools + C7eq/C7ax structures (`discover.npz`), shooting reference (`reference.npz` + `reference_enriched.npz`: 450 configs, 62 in TS, 20.0 M MD steps), velocity-refresh shooting (`refreshed.npz`), lag-scan starts |
| `examples/committor_alanine_dipeptide/results_charmm36/` | `m2_summary.json`, `m3b_v1/`, `m3b_v2/` per-seed curves |
| `docs/committor.md` | full method notes, results tables, known limits, milestone table |
| `tests/test_committor_*.py` | 40+ tests; `pytest -m "not slow"` runs in under a minute |

Not in the repo (optional, in the tarball the PI received): the large swarm HDF5 files
of the M2 lag scan and of M3b. They are needed only to re-run old analyses.

## 4. Results so far — and the lessons they force

### Toy (overdamped 2-D Wolfe–Quapp, kT = 1): all pass
* Shooting matches the exact committor (|z| ≤ 1.4).
* Committor from recorded discovery swarms: r(TS) 0.996, RMSE(TS) 0.044 (8 runs each way).
* Closed loop from a deliberately poor CV (x only): 10/10 seeds resolve both channels,
  RMSE(TS) 0.033 median, ~half the MD of fixed-CV + offline training.
* **These do not transfer** to MD. Treat toy results as unit tests, not evidence.

### Alanine dipeptide, vacuum, 300 K, CHARMM36 stand-in (CHARMM27 is the target FF)
Reference: 450 held-out configurations, 62 in TS, shooting noise floor RMSE(TS) 0.038.

| finding | numbers |
|---|---|
| Velocity resampling every 20 fs does **not** change the committor | RMS diff 0.095 vs 0.075 expected from noise; mean shift +0.039 ± 0.015 |
| …but slows commitment 13× (rates from resampled chains are meaningless) | 11,125 vs 865 MD steps per shot |
| Swarms of 2–50 fs cannot be learned from (worse than the geometric CV) | RMSE(TS) 0.34–0.47 vs 0.31 for the CV; 8× training did not help |
| Long swarms must stop on basin entry | at 500 fs only 89 endpoints in basin A vs 2,057 when stopped |
| Discovery swarms as recorded (the toy protocol) | r(TS) 0.81, RMSE(TS) 0.20 — fails |
| Best M2 protocol, **chosen post hoc** | discovery + stopped ≤1 ps swarms: RMSE(TS) 0.103 — probably optimistic, see below |
| Closed loop M3b, protocol v1 (3 seeds) | RMSE(TS) 0.29–0.38 — **fail** |
| Closed loop M3b, protocol v2 (3 seeds) | RMSE(TS) 0.30–0.39 — **fail** |
| Pooled v2 learning swarms, retrained | RMSE(TS) 0.149: the learner works with enough well-placed data |
| Supervised 5-fold CV on the reference itself | RMSE(TS) 0.120 (45 distances), 0.151 (φ/ψ only) |
| Learning starts with mixed outcomes in the loop | 0–1 % in five of six runs (≈75 % expected for a TS start) |

**Lessons — do not relearn these:**
1. Learning data must be trajectories run to commitment (stop on basin entry, check
   every ~20 fs, cap ≥ 3 ps here). Short steering swarms are for steering only.
2. The bottleneck is *coverage of the transition region*. Committor-weighted episodes
   cross the barrier as fast as real transition paths and leave few anchors there;
   restart selection by a wrong model is self-reinforcing.
3. Early stopping must use a model-free target (fully committed held-out swarms).
   The held-out self-consistency loss is minimised by a constant function.
4. The M2 "pass" and all M3b scores used **one** reference set, generated by the same
   kind of greedy discovery run as the M2 training data. It is now a *development set*
   only. Its TS points are nearer the M2 training starts than the loop's (median
   feature distance 4.4 vs 5.5): scores on it favour discovery-like generators.
5. The gate "less MD than the shooting reference" was a weak baseline (the reference
   was deliberately over-sampled). Compare generators **at equal MD budget**.
6. Vacuum alanine dipeptide is CPU work: ~650–800 MD steps/s per core (CMAP is
   ~2/3 of the cost); GPUs do not help at 22 atoms. Parallelise over processes,
   one single-threaded OpenMM Context each (`m2_study.py` shows the pattern).

## 5. Plan for the cluster phase

Phases are sequential; each ends with a written note in `handoff/LOG.md` and a
commit. **Gates and protocols for Phases 1–2 are fixed in `handoff/PREREGISTRATION.md`.
Do not change them after the first production run of that phase; if a change is
unavoidable, write an amendment there (dated, with the reason) *before* looking at
any affected result.**

### Phase 0 — environment, reproduction, CHARMM27 (≈ 1 day, little compute)
1. `bash handoff/setup_env.sh` (conda env; installs torch CPU, OpenMM, SciPy; runs the
   fast tests). Adapt module loads to the cluster.
2. Reproduce on one node: `pytest -m "not slow"`; `python benchmarks/committor_toy.py`
   (M0 max |z| < 4; M1 gate PASS); a 1-round smoke of
   `examples/committor_alanine_dipeptide/m3b_loop.py --smoke --reference
   examples/committor_alanine_dipeptide/data_charmm36 --out /tmp/smoke`.
3. **CHARMM27 system.** The target is CHARMM27 (as Pharos). Easiest route: GROMACS
   ships `charmm27.ff`; build ACE-ALA-NME with `gmx pdb2gmx -ff charmm27 -water none`,
   then load it in OpenMM with `app.GromacsTopFile(top, includeDir=<gromacs share/top>)`.
   Add a `top=` route to `adp.build_simulation` (keep the PSF route and the stand-in).
   **Check atom order** matches `PHI_ATOMS`, `PSI_ATOMS`, `HEAVY_ATOMS` in `adp.py`
   (the tests in `tests/test_committor_adp_example.py` assert names for the PDB order;
   add the same assertion for the CHARMM27 topology). Validate: energy-minimised
   structure lands in C7eq; 5 ns plain MD from C7eq stays in the C7eq region; record
   steps/s. Ask the PI if the GROMACS route is unavailable.
4. Write the scheduler wiring: `handoff/jobs/run_task.sh` executes line
   `$TASK_ID` of a task file; `slurm_array.sbatch` / `pbs_array.pbs` wrap it. Edit
   partitions/accounts/module loads with the PI.

**Gate 0:** tests pass; toy benchmarks reproduce; CHARMM27 system validated; one
array job of 4 trivial tasks ran.

### Phase 1 — CHARMM27 data and a sealed, unbiased test set (≈ 2–3 days)
1. Re-run `m2_study.py discover`, `reference`, `enrich` with CHARMM27 → new
   *development* reference (do **not** mix with the CHARMM36 data; keep both).
2. **Build the sealed test set** exactly as in PREREGISTRATION §1: two-way shooting
   from development TS points to harvest reactive (A→B) trajectories, uniform sampling
   of frames along them (this weights configurations like the physical transition-path
   ensemble, ρ q(1−q)), plus a matched set drawn from greedy discovery runs with fresh
   seeds; shoot every test configuration 100 times. Write it to
   `results_charmm27/sealed_test/` and record its SHA-256 in `PREREGISTRATION.md`.
3. After sealing, nobody tunes anything against it. Development and debugging use the
   development reference only.

**Gate 1:** ≥ 120 sealed test configurations with reference q in (0.05, 0.95) from the
transition-path part; shooting noise floor reported; hash recorded.

### Phase 2 — the generator comparison (the paper's core experiment)
Pre-registered in PREREGISTRATION §2: six shooting-point generators (greedy PathGennie
discovery, closed loop v2 unchanged, hybrid discovery+model selection, high-T MD,
an AIMMD-like committor-guided TPS baseline, uniform-from-discovery control), one
fixed learner, budgets 0.5–8 M MD steps, 5 seeds each, learning curves on the sealed
test set. Implement generators behind one interface (suggested:
`pathgennie/committor/generators.py`, each `generate(engine, budget, rng) -> list of
start coordinates`, logging the MD steps it spent). Develop and debug every generator
against the **development** reference at small budget first; then freeze code (tag
the commit) and run production.

**Gate 2:** all runs complete; the primary endpoint and both secondary analyses are
reported exactly as pre-registered, whatever they show.

### Phase 3 — decide with the PI (do not start without them)
Possible directions, depending on Phase 2: explicit-solvent check of the velocity
result; CLN025 or OAMe-G2; rates from the learned committor (Hill relation / RETIS);
high-dimensional path refinement from committor level sets.

## 6. Working rules

* **Honesty over gates.** Report failures as plainly as passes, with numbers. Never
  re-run with tweaks against a test set until something passes. Separate
  "development", "pre-registered production" and "exploratory" results in every table.
* **Seeds and provenance.** Every production run writes a JSON with: git commit,
  protocol version, seed, force field, MD steps (counted as integrated, incl. runners
  and generation cost), wall time, and the scores.
* **Git.** Work on branch `ccr-54adcbf4-19djaj` (or a branch off it, as the PI
  prefers). Small commits; never commit trajectories > 50 MB (keep them on scratch and
  list their paths in `handoff/LOG.md`). Do not push to `main`.
* **Ask the PI** (do not decide alone): any change to the reframed question, any
  pre-registration amendment, new systems, anything beyond ~2,000 core-hours, and any
  claim wording for the paper.
* **Keep `handoff/LOG.md`** current: date, what ran, where outputs are, what it
  showed, what is next. It is the next agent's handoff.

## 7. Practical notes and pitfalls

* OpenMM Langevin noise is not reproducible per segment unless the Context is
  reinitialised (`OpenMMEngine(..., reproducible=True)`, ~30× slower for short
  segments). Seeded runs agree statistically, not bitwise. Selection and velocity
  draws *are* seeded.
* In worker processes set `torch.set_num_threads(1)` and `OMP_NUM_THREADS=1`;
  otherwise processes oversubscribe cores.
* `SwarmRecorder(keep_coords=True)` keeps `FrameCoords` (with box) for restarts; memory
  grows with swarms — fine for 22 atoms, not for solvated systems.
* `CommittorLoop.md_steps` counts trials at nominal length, runners at τ2, learning
  swarms at steps actually integrated.
* Basin entry inside driver cycles is checked only at segment ends; use
  `run_swarms(check_every=...)` for anything longer than a few tens of fs.
* `committor_scores` quotes TS metrics on reference q in (0.05, 0.95); always quote
  them with the number of TS points and the shooting-noise floor.
* The φ window in which this system commits (CHARMM36): φ ≈ 95–160°; the C7eq→C7ax
  crossing goes through φ = ±180°. Expect CHARMM27 to differ somewhat.
* Discovery with the default softmax at σ = 0.5 failed to reach C7ax in 600 cycles;
  σ = 0.2 reaches it in all 40 runs (median ~200 cycles).
