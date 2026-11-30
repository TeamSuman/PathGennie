# Prompt to start the cluster agent

Start Claude Code in the repository root on the cluster login node (or an interactive
node), on branch `ccr-54adcbf4-19djaj`, and paste the text below as the first message.

---

You are taking over the committor-learning project in this repository from a previous
agent. Read `CLAUDE.md`, `handoff/HANDOFF.md` and `handoff/PREREGISTRATION.md` in full,
then `docs/committor.md` sections M2 and M3b.

Then do Phase 0 from HANDOFF §5:
1. Set up the environment (`handoff/setup_env.sh`; adapt module loads for this cluster
   and tell me what you changed).
2. Reproduce: fast tests, `benchmarks/committor_toy.py`, and the `m3b_loop.py --smoke` run.
3. Build the CHARMM27 alanine dipeptide system (GROMACS `charmm27.ff` route preferred),
   add it to `adp.build_simulation`, and validate it as described.
4. Wire the batch scheduler with a 4-task test array.

Before you submit any batch job, show me the job script and the resources it requests.
Stop after Gate 0 and report: what passed, what failed (with numbers), the measured MD
speed per core with CHARMM27, and your proposed resource plan for Phase 1. Start
`handoff/LOG.md` entries as you go.

Cluster facts you will need (fill in before pasting):
- Scheduler: SLURM / PBS — partition/queue: ____ — account: ____
- Cores per node: ____ — max walltime: ____ — scratch path: ____
- How to get conda/mamba: ____ — GROMACS module (for charmm27.ff): ____
