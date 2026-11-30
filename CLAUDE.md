# Instructions for Claude Code agents in this repository

## Current mission
You are continuing the committor-learning work on the cluster. **Before doing anything
else, read `handoff/HANDOFF.md`, then `handoff/PREREGISTRATION.md`, then the latest
entries of `handoff/LOG.md`.** They hold the context, results, lessons and the plan.
Background on the method and all results so far: `docs/committor.md`.

## Non-negotiable rules
- Protocols and gates in `handoff/PREREGISTRATION.md` are frozen once a phase's first
  production run starts. Changes only as dated amendments written *before* looking at
  affected results. Never tune against the sealed test set (`results_charmm27/sealed_test/`).
- Report failures as plainly as successes, with numbers. Label every result as
  development, pre-registered production, or exploratory.
- Count every integrated MD step (generation, runners, shooting, learning swarms).
- Ask the PI before: changing the research question, amending the pre-registration,
  adding systems, or jobs beyond ~2,000 core-hours.
- Keep `handoff/LOG.md` current (date, what ran, where outputs live, what it showed, next step).

## Practicalities
- Branch: `ccr-54adcbf4-19djaj`. Small commits; never commit files > 50 MB or raw
  trajectories (keep them on scratch, list paths in the log). Do not push to `main`.
- Environment: `bash handoff/setup_env.sh` (conda env `pathgennie-committor`).
- Tests: `pytest -m "not slow"` (< 1 min); `pytest -m slow` for the closed-loop toy test.
- Vacuum alanine dipeptide is CPU work (~650–800 steps/s per core). One single-threaded
  OpenMM Context per process; `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)` in workers.
- Batch work: write one command per line into a task file and submit
  `handoff/jobs/slurm_array.sbatch` or `handoff/jobs/pbs_array.pbs` (both run
  `handoff/jobs/run_task.sh`).
