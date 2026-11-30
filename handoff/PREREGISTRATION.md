# Pre-registration: shooting-point generators for committor learning

**Written:** 2026-11-30, before any CHARMM27 data exist and before any generator other
than G1/G2 was implemented. **System:** alanine dipeptide, vacuum, CHARMM27, 300 K,
Langevin (friction 1/ps, 1 fs), basins A = C7eq (φ,ψ) = (−150°, 170°), B = C7ax
(90°, −50°), each a ±10° square in both dihedrals (`adp.basins()`).

**Rules.** Nothing below may change after the first production run of the phase it
belongs to. Bugs may be fixed; a fix that can change results is an *amendment*:
append it to the log at the end of this file, dated, with the reason, **before**
looking at any affected result, and re-run everything it affects. Development and
debugging use the *development* reference only, never the sealed test set.

If CHARMM27 cannot be built, the PI decides whether to proceed with CHARMM36; record
that decision as an amendment.

---

## §1 Sealed test set (Phase 1)

**Development reference (not sealed):** `m2_study.py discover`, `reference`, `enrich`
with CHARMM27 and the script defaults (12 training + 8 held-out discovery runs each
way at σ = 0.2; 300 uniform configurations at 20 shots, mixed ones topped to 100;
150 enrichment configurations at 100 shots from the φ window where the first pass
found mixed outcomes — set `--phi-window` from the development data and record it here).

**Part T — transition-path ensemble (primary test set).**
1. Seeds of the chains: 10 development-reference configurations with
   0.2 < q_dev < 0.8, drawn uniformly at random (seed 31001). If fewer than 10
   qualify, use all with 0.1 < q_dev < 0.9.
2. From each, two-way shooting (fresh Maxwell–Boltzmann velocities v; forward with v,
   backward with −v; each half run until basin entry, checked every 20 fs, cap
   30,000 steps) until a reactive path (one end in A, the other in B) is obtained.
   Store frames every 20 fs.
3. TPS chain from each initial path: 200 two-way shooting moves; shooting point drawn
   **uniformly** among the path's frames outside both basins; accept the new path if
   reactive, otherwise repeat the old path (standard TPS; with uniform selection the
   acceptance needs the path-length ratio correction `min(1, L_old / L_new)` in frames
   outside the basins — implement it). Discard the first 50 moves of each chain.
4. Candidate frames: all frames outside both basins of the retained paths, each path
   counted once per move it occupies. Draw 400 frames uniformly from this multiset
   (seed 31002), without replacement of identical (path, frame) pairs.
5. Shoot each drawn frame 100 times (fresh velocities, stop on basin entry checked every
   20 fs, cap 60,000 steps). Exclude frames with < 80 committed shots (report how many).
6. If fewer than 120 frames have 0.05 < q < 0.95, draw further frames in batches of 100
   by the same rule until there are 120 or 800 frames have been drawn; report the
   number of batches.

**Part D — discovery-like (secondary test set).** 8 new greedy discovery runs each way
(seeds 50000–50015, otherwise as the development `discover` stage). 300 anchors outside
the basins drawn uniformly (seed 31003), 100 shots each as in step 5.

**Sealing.** Write `results_charmm27/sealed_test/{T,D}.npz` (coords, n_a, n_b, n_open,
steps, provenance), compute SHA-256 of both, and record them here with the commit hash.
From then on the sealed set is read only by the final evaluation script.

**Also report (context only):** shooting-noise floor for RMSE(TS) on each part; a
5-fold cross-validated supervised fit to Part T (the "ceiling"); MD steps spent.

## §2 Generator comparison (Phase 2)

### Fixed learner L (identical for every generator)
* Features: the 45 heavy-atom distances (`adp.heavy_atom_distances`).
* Data: every swarm the generator recorded in `SwarmDataset` format whose start lies
  outside the basins. Committed shooting trajectories enter as swarms (start =
  shooting point; trials = the independent or ±v trajectories from it).
* `train_ensemble(data, 4, hidden=(128, 128), steps=6000, lr=2e-3, ema=0.98,
  val_fraction=0.15, patience=10, seed=1000 + run_seed)`, trained from scratch at each
  evaluated budget.
* *Learning swarms* (used by every generator that places starts): 4 trials, fresh
  velocities, stop on basin entry checked every 20 fs, cap 3,000 steps
  (`run_swarms(..., n_trials=4, n_steps=3000, check_every=20)`).

### MD accounting
All integrated steps count: generation, runners (τ2), shooting, learning swarms,
any preparation. Budgets B ∈ {0.5, 1, 2, 4, 8} × 10⁶ steps. A run stops at the first
point where it would exceed B; the data recorded up to B are evaluated.

### Generators
Non-adaptive generators spend **30 % of B** on generation and the rest on learning
swarms from starts drawn as stated; they are run separately for each B. Adaptive
generators run once to 8 × 10⁶ steps and are evaluated on the data recorded up to each B.

* **G1 greedy PathGennie.** Discovery runs alternating C7eq→C7ax and C7ax→C7eq
  (`TargetMetric` on (φ,ψ) with periodic 360°, softmax σ = 0.2, τ1 = 20, τ2 = 40,
  N = 16, max 1,500 cycles), until 30 % of B is spent (the run in progress is
  finished and counted). Learning starts: anchors outside the basins, uniform at random
  without replacement.
* **G6 geometric stratification (control for G3).** As G1, but learning starts are
  stratified over 10 equal bins of s = d_A / (d_A + d_B), with d the periodic (φ,ψ)
  distance to each basin centre; equal numbers per occupied bin.
* **G4 high-temperature MD.** Plain Langevin MD at 500 K, two trajectories from C7eq and
  two from C7ax, run in parallel until 30 % of B is spent; frames every 1 ps outside
  the basins; learning starts uniform among them; learning swarms at 300 K.
* **G2 closed loop.** `m3b_loop.py` protocol v2 exactly as committed (φ-only bootstrap
  CV), rounds continued until 8 × 10⁶ steps.
* **G3 hybrid.** Round 0: G1 discovery until 1.5 × 10⁵ steps are spent (finish the run
  in progress). Each round: train L on everything recorded; candidates = all recorded
  anchors and swarm starts outside the basins; draw 150 starts without replacement
  with probability ∝ q̂(1 − q̂) + 0.02 (q̂ = ensemble mean), of which 30 instead by largest
  ensemble standard deviation; run learning swarms from them; then one new G1 discovery
  run in each direction to refresh candidates. Repeat until 8 × 10⁶ steps.
* **G5 committor-guided TPS (AIMMD-like baseline).** Initial reactive path: one G1
  discovery run C7eq→C7ax (counted). Two-way shooting moves as in §1, but the shooting
  point is drawn with probability ∝ exp(−logit(q̂)² / 2) over frames outside the basins
  (uniform until the first model exists), with the corresponding acceptance correction.
  Every shot (both halves, run to commitment, cap 3,000 steps) is recorded as a swarm of
  2 trials. Train L every 50 shots. Continue until 8 × 10⁶ steps.

Seeds: run seeds 0–4 for every generator and budget; MD seeds derived as
`10000 × generator_index + 100 × run_seed + budget_index`.

### Endpoints
* **Primary:** RMSE(TS) on sealed Part T at B = 4 × 10⁶, five seeds per generator.
* **Primary comparisons** (one-sided Mann–Whitney U on the five seeds, Holm-corrected
  over the three, α = 0.05):
  1. G1 < G4 (PathGennie discovery is a better generator than high-T MD);
  2. G3 < G2 (hybrid fixes the closed loop);
  3. G3 < G5 (hybrid beats committor-guided TPS).
  Report effect sizes (median difference with the range) whatever the p-values.
* **Secondary:** (a) learning curves, RMSE(TS) and r(TS) on Part T vs B, all generators;
  (b) MD steps to RMSE(TS) < 0.15 on Part T (log-linear interpolation between budgets;
  "not reached" if never); (c) the same scores on Part D and on the development
  reference, side by side, to measure generator–test-set affinity;
  (d) G3 vs G6 (does model-based selection beat geometric stratification).
* **Always report:** number of TS points, shooting-noise floor, the supervised ceiling,
  per-seed values, and any run that crashed or was excluded (with the reason).

### Explicitly exploratory (label as such)
Generation fraction other than 30 %; ensemble size; feature sets; G3 selection weights;
any additional generator.

---

## Amendment log
*(date — what changed — why — which results it affects — written before seeing them)*

## Sealing record
*(Part T SHA-256, Part D SHA-256, commit hash, date)*
