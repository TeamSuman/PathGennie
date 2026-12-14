# Configuration reference (`input.yaml`)

Each case is driven by an `input.yaml` with a backend block plus `pathgennie`,
`projection`, and `convergence` sections. This page documents every key,
including the ones added in v0.2.0. Keys not listed keep their pre-v0.2.0
behaviour, and omitting the new keys reproduces the original defaults.

## Top-level layout

```yaml
workdir: pathgennie_run          # output/scratch root (per backend default)

amber:        { ... }            # exactly one backend block:
# gromacs:    { ... }            #   amber | gromacs | openmm
# openmm:     { ... }

pathgennie:   { ... }            # adaptive-sampling settings
projection:   { ... }            # coords -> CV
convergence:  { ... }            # when to stop
md:           { ... }            # optional: MD control overrides
output:       { ... }            # optional: output file names
log:          { ... }            # optional: streaming cycles.csv / trials.csv
```

## `pathgennie` block

| Key | Type | Default | Meaning |
|---|---|---|---|
| `mode` | `escape` \| `target` | `escape` | Directed (`target`) vs blind/escape search. |
| `tau1_steps` | int | — | Sampler segment length (steps). |
| `tau2_steps` | int | — | Runner segment length (steps). |
| `max_trial` | int | — | Swarm size `N` per cycle. |
| `max_cycle` | int | — | Maximum cycles. |
| `sigma` | float | — | Selection temperature (small = greedy, large = random). |
| `temperature` | float | 300 | MD temperature (K). |
| `save_freq` | int | 10 | Save a frame every this many cycles. |
| `save_at` | `start` \| `end` \| `final` | `start` | Which cycles are saved every `save_freq` (N). `start`: cycles 0, N, 2N, ... (`cycle % N == 0`). `end`: the end of each block of N cycles, i.e. cycles N-1, 2N-1, ... (`(cycle+1) % N == 0`; the last cycle of a run whose length is a multiple of N is saved). `final`: no periodic frames, only the final frame. In every case the **final** state (converged, `max_cycle` reached, stopped or interrupted) is always saved as the last frame, unless it was already saved (by the `start`/`end` grid or by `save_subframes`). The per-cycle progress print (`verbosity`) does not depend on `save_at`. (`freq` and `both` were never released and are rejected.) |
| `flush_freq` | int | 100 | Every this many completed cycles, rewrite the restart file, `metrics.csv` and the trajectory on disk (atomically); also done on Ctrl-C/error. `0` disables this cycle trigger. Independent of `checkpoint_freq`. The files of a completed run are identical to the end-of-run output. |
| `flush_interval_s` | float | 900 | Also flush once this many seconds have passed since the last flush, so slow-cycle runs (e.g. walltime-limited jobs) still leave output behind. `0` disables this time trigger. A flush happens when **either** trigger fires. Trade-off: each flush rewrites **all** frames (O(frames)) and the restart file (O(1)); with very large trajectories raise `flush_freq` / `flush_interval_s`, or set both to `0` to write only on interruption and at the end. |
| `stop_signal` | str \| null | null | CLI only (`pathgennie-openmm`, `pathgennie-amber`, `pathgennie-gromacs`, or `pathgennie openmm|amber|gromacs`): name of a signal (`TERM`, `USR1`, ...) that makes the run finish the **current cycle**, write its final state (restart file, last frame, metrics, trajectory) and exit with status `128 + signum` (only if the run was actually cut short, see below). Null installs no handler. |
| `restart_from` | path | none | OpenMM: start from an XML State written by a previous run (positions, velocities, box); `initial` coordinates and `equilibration_steps` are then skipped. Chains runs without losing the final state. A checkpoint resume (`checkpoint_path`) takes precedence. It must not be the same file as this run's own `output.restart` (rejected). In `escape` mode, `distance_from_start` is measured from the restart state, not from the first run's start. |
| `target_projection` | list[float] | — | Required when `mode: target`. |
| `escape_metric` | `distance_from_start` \| `cv0` | `distance_from_start` | Escape scoring. Shared by all three backends since v1.4; previously OpenMM hardcoded `distance_from_start` while AMBER/GROMACS used `cv0`. |
| `reject_worse_tau2` | bool | false | Keep the sampler if the runner regresses. |
| `reject_worse_anchor` | bool | false | Keep the old anchor if the candidate regresses. |
| **`devices`** | list[int] | none | **v0.2.0** — GPU indices to spread the swarm across. |
| **`workers_per_device`** | int | 1 | **v0.2.0** — concurrent segments per GPU (replaces `tau1_workers`). |
| **`seed`** | int | none | **v0.2.0** — master RNG seed (selection + per-segment seeds). |
| **`reproducible_md`** | bool | `true` if `seed` | OpenMM: also seed the Langevin noise of the primary Context (at build time) and of the pooled Contexts (once, at construction; no per-segment Context rebuild, so seeded runs are as fast as unseeded ones). Each Context's seed is derived from `(seed, context index)` via `numpy.random.SeedSequence`, so neighbouring master seeds give unrelated streams. Thermostat noise is exactly reproducible only with one worker; velocity draws and selection are always seeded. `false` leaves the noise of the primary and the pooled Contexts unseeded. On `restart_from` or a checkpoint resume with the same seed, the Langevin noise streams restart from the beginning (a resumed run is not a bit-exact continuation of the interrupted one). |
| **`profile`** | `discovery` \| `sampling` | none | **v0.2.0** — goal preset; fills defaults below explicit keys. |
| `tau1_workers` | int | — | Legacy alias for `workers_per_device`. |
| **`scheme`** | `parallel` \| `serial` | `parallel` | Trial scheme, see below. |
| **`serial`** | mapping | — | Options of the serial scheme, see below. |

> **Frame spacing.** With `trajectory_dt`/`save_freq` the saved frames are on a uniform grid only for an uninterrupted run. A stop/resume (`stop_signal`, `restart_from`) and the always-saved final frame (written even when `max_cycle` is not a multiple of `save_freq`) produce off-grid frames, so the time stamps written from a uniform `dt` are not exact for those frames.

### Final state and restart file

Every run writes its final anchor state to a restart file in the output directory
(`output.restart`; set it empty/`false` to disable): `restart.xml` (OpenMM XML State
with positions, velocities and box), `restart.rst7` (AMBER) or `restart.gro` plus
`restart.cpt` when present (GROMACS). It is refreshed at every flush, so an
interrupted run leaves a usable one. Start the next run from it with
`pathgennie.restart_from` (OpenMM) or by pointing the AMBER/GROMACS initial
structure at it. Note that each cycle's tau1 samplers draw fresh velocities by
design, so the restarted state's velocities are preserved in the state itself but
the first swarm re-randomises them.

### Stopping cleanly before walltime (`stop_signal`)

The driver never installs signal handlers. It exposes `PathGennieDriver.request_stop()`
(or a `threading.Event` passed as `stop_event`), checked between cycles; the run
completes the current cycle and leaves through the normal final-state path.

The command-line tools install a handler only if `pathgennie.stop_signal` is set (default
`null`, no handler). The handler just sets that flag; further signals while the run is
finishing are ignored. If the signal already has a handler (or is ignored, or is
handled outside Python) it is left alone and a warning is printed. After the final
outputs are written the process exits with `128 + signum` and a downstream stage is
skipped, **but only if the run was actually cut short** (`driver.stopped_early`). A
signal that arrives during the last cycle, or the cycle that converges, finds nothing
left to stop: the run completes normally, the downstream stage runs and the exit status
is 0. If the signal comes before the first cycle completes, no trajectory is written
(there are no frames), `metrics.csv` has only its header, and the exit status
is still `128 + signum`. When HDF5 storage (`checkpoint_path`) is set, a run cut short
also writes a checkpoint at its last completed cycle, so a resume does not repeat
cycles.

Library use: the commands above are the only place a handler is installed, but
`pathgennie.core.stopsignal.run_with_stop_signal` (used by the three commands
above) raises `SystemExit(128 + signum)` after a signal stop, so a caller
that sets `stop_signal` and calls the backend's `run()` from Python must be prepared to
catch `SystemExit`. `PathGennieDriver.run()` itself never raises it; use `request_stop()`
and check `driver.stopped_early`.

With Slurm, `--signal=B:...` delivers the signal to the batch shell only (not to the
job's other processes), so the script has to forward it to PathGennie. Do **not**
signal the whole process group instead (e.g. plain `--signal=USR1@600` without `B:`,
which signals every step, or `kill -TERM -- -$pgid`): the MD children that PathGennie
launches (`gmx mdrun`, `pmemd`, ...) would receive the signal too and die mid-segment,
failing the in-flight cycle instead of letting it finish. Forward to the PathGennie
PID only (the grace window is yours to choose):

```bash
#SBATCH --signal=B:USR1@600      # USR1 to the batch script 600 s before walltime
pathgennie-openmm --case . &    # stop_signal: USR1 in input.yaml
pid=$!; trap 'kill -USR1 $pid' USR1
while kill -0 $pid 2>/dev/null; do wait $pid; done; wait $pid
```

(or `--signal=B:TERM@600` with `stop_signal: TERM`). The stop happens at a cycle
boundary, so the swarm segments (`ThreadPoolExecutor` tasks) and the tau2 run of the
current cycle in flight must **finish first**; choose a grace window longer than one
cycle plus the final writes.

### Selection rule of the parallel scheme: `selection`

```yaml
pathgennie:
  selection: first_accept      # softmax (default) | first_accept
  accept_batch: 12             # first_accept: samplers run at a time (0 = all max_trial at once)
  runner_velocities: continue  # continue (default) | fresh: redraw the velocities of the tau2 runner
  trial_log: trials.jsonl      # one JSON line per cycle; appended to, also on a fresh run
```

`first_accept` takes the samplers in index order and extends the first that beats the anchor; if none of
`max_trial` does, one unbiased `tau1 + tau2` segment from the anchor is the candidate. It is close in purpose to
`scheme: serial` below, which compares with the record (or the anchor), has `max_try` and censoring, and derives its
seeds per probe. `selection: first_accept` cannot be combined with `scheme: serial`. A selection memory
(`PathGennieDriver(memory=...)`) is available from Python only.

### Trial scheme: `parallel` or `serial`

`parallel` (the default, unchanged) runs `max_trial` samplers per cycle and draws
one by softmax over their metrics (`sigma`).

`serial` is the probe-until-accepted scheme of the original PathGennie (0.0.0):
samplers of `tau1_steps` are started from the anchor one after another, each with
fresh velocities, until one beats the acceptance threshold; that sampler is
extended by `tau2_steps` and committed. There is no softmax, so `sigma` and
`max_trial` are not used. The number of probes a cycle needs is geometric in the
per-probe success probability, which makes it an observable of the landscape
(logged as `n_trials` in `cycles.csv`).

```yaml
pathgennie:
  scheme: serial
  serial:
    accept: record      # record: beat the best committed metric so far (0.0.0) | anchor: beat the current anchor
    max_try: 1000       # probes before the cycle is censored
    batch_size: auto    # probes run concurrently (auto = executor workers; 1 = strictly one at a time)
    on_max_try: best    # censored cycle: commit the best probe | stay: keep the anchor
    min_gain: 0.0       # accept only if metric > threshold + min_gain
```

Probes from one anchor are independent, so running `batch_size` of them at once
and accepting the *first success in index order* has the same statistics as a
one-at-a-time loop; probes after the accepted one are wasted compute but are
logged (`after_accept`). Per-probe seeds are derived from one master draw per
cycle, so for a seeded run `batch_size` changes the speed, not the result.

### Multi-GPU example

```yaml
pathgennie:
  mode: escape
  tau1_steps: 5
  tau2_steps: 10
  max_trial: 10
  devices: [0, 1, 2, 3]     # 10 samplers spread across 4 GPUs
  workers_per_device: 1
  seed: 12345               # reproducible run
  max_cycle: 5000
  save_freq: 2
  sigma: 0.25
  temperature: 300
```

### Profiles

`profile` selects a `RunProfile` whose values are used **only where you did not
set a key explicitly** (explicit always wins). See
[strategy-profiles.md](strategy-profiles.md).

```yaml
pathgennie:
  profile: discovery        # fast candidate paths (greedy, ultrashort, geometric CV)
  devices: [0, 1]           # explicit keys still override / extend the profile
```

## `projection` block

```yaml
projection:
  module: phi_psi           # a .py file in the case directory
  function: phi_psi_cv      # called as function(coords, **other_keys)
  periodic: [360.0, 360.0]  # optional: per-component CV period
  # any additional keys are passed through as kwargs
```

`module`/`function` name a Python file in the case directory; the remaining keys
become keyword arguments. The function maps `(n_atoms, 3)` Angstrom coordinates
to a CV vector.

### `periodic` — required for dihedral CVs

| Value | Meaning |
|---|---|
| omitted | every component non-periodic (previous behaviour) |
| `360.0` | that component is an angle in degrees |
| `6.283185` | that component is an angle in radians |
| `null` | that component is non-periodic (distance, PCA projection, …) |

`periodic` is consumed by the progress metric, not passed to your projection
function. Without it, two angles either side of the ±180° branch cut are scored as
~360° apart when they are adjacent: on a real alanine-dipeptide run a ψ change of
16.1° was scored as 343.9°, inflating the metric ~10× and rewarding the sampler for
crossing the cut rather than making progress. Mixed spaces are supported, e.g.
`periodic: [360.0, null]` for an angle plus a distance.

## `convergence` block

```yaml
convergence:
  module: phi_psi
  function: reached_phi_psi
  target: [60.0, 40.0]      # extra kwargs passed to the function
  tolerance: 15.0
```

The function returns `True` when the path is done.

!!! warning "Stop on the product, not on progress"

    It is tempting to reuse the `projection` CV as the convergence test — stop
    once the progress coordinate passes a threshold. That is safe only when the
    intended product is the **sole** accessible route to that threshold.

    A criterion written as a *difference of distances*,
    `d(A-B) - d(A-C) > threshold`, is satisfied by `d(A-B)` growing alone; it does
    not require the second bond to form. On a system with a competing channel,
    every run can report `Converged` while none produces the intended product —
    this was observed on a tertiary substitution test, where all 10 seeds
    converged and none formed the product bond (the leaving group departed while
    the nucleophile stayed 2.7–3.0 Å away, never bonding).

    Prefer a condition on the product state:

    ```python
    def reacted(coords, **kwargs):
        return bool(d(A, C) < 2.1 and d(A, B) > 3.0)   # both bonds must be right
    ```

    Drive on a progress CV; stop on a product-specific condition. See the
    [QM/MM workflow](qmmm-workflow.md#convergence-criteria-drive-on-progress-stop-on-product)
    for the full case.

## `md` block (optional)

Backend-specific MD control overrides, e.g. AMBER `mdin` controls or GROMACS
`mdp` controls:

```yaml
md:
  system: explicit          # AMBER: explicit | implicit | vacuum
  controls: { ntpr: 0 }     # merged over the backend defaults
  extra_text: ""            # appended verbatim to mdin (AMBER)
```

## `log` block (optional)

Streams two CSV files into the output directory while the run proceeds, for both
trial schemes (absent block = no log, as before):

```yaml
log:
  directory: .              # relative to the output directory
  cycles: cycles.csv        # one row per cycle
  trials: trials.csv        # one row per evaluated trial; false to disable
  flush_every: 1            # flush to disk every N cycles
  observables:              # optional: f(coords_A, **args) -> dict, evaluated on each committed frame
    module: projection
    function: log_observables
    cutoff: 8.0             # extra keys are passed as arguments (topology-derived ones added as for projection)
```

`cycles.csv`: `cycle, scheme, n_trials, n_failed, threshold, anchor_metric,
record, n_above_anchor, n_above_record, chosen_trial, chosen_metric,
chosen_prob, tau2_metric, committed_metric, accepted, censored, wall_s`, then one
column per observable key. `threshold` is empty for `parallel`, `chosen_prob`
for `serial`; `chosen_trial + 1` is the number of probes a serial cycle needed.
`trials.csv`: `cycle, trial, batch, metric, above_anchor, above_record, prob,
chosen, after_accept` — `max_trial` rows per parallel cycle, a variable number
per serial cycle. Observable keys that first appear after the header was written
go to `cycles_extra.csv` (`cycle, key, value`). On a checkpoint resume the files
are appended to.

## `output` block (optional)

```yaml
output:
  trajectory: reactive_path.dcd
  metrics: metrics.csv
  wrap_pbc: false           # AMBER: wrap frames into the primary cell
```

## Backend blocks (essentials)

```yaml
amber:
  topology: system.prmtop
  initial_restart: start.rst7
  executable: pmemd.cuda
  # mpi_launcher / mpi_ranks / mpi_launcher_args (optional)

gromacs:
  topology: topol.top
  initial_structure: start.gro
  mdp: md.mdp
  executable: gmx
  # maxwarn / grompp_args / mdrun_args (optional)

openmm:
  # system/topology files and platform settings (see examples/)
```

> **Downstream stages (`weighted_ensemble` / `opes`).** Set
> `pathgennie.downstream: weighted_ensemble` plus a top-level block of that name and
> the backend `run()` loaders launch the stage automatically after path discovery,
> writing `free_energy.csv` (and `rate_constants.json` when recycling is enabled).
> The Python API remains available — see
> [weighted-ensemble.md](weighted-ensemble.md).
