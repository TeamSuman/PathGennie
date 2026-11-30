# Development data — alanine dipeptide, vacuum, CHARMM36 stand-in

Produced by `m2_study.py` (stages `discover`, `reference`, `enrich`, `refreshed`) in the
cloud session, force field `charmm36_2024.xml` (NOT CHARMM27). Use as a development set
for debugging only; it is not a test set (see `handoff/HANDOFF.md` §4, lesson 4).

| file | content |
|---|---|
| `discover.npz` | `c7eq`, `c7ax` structures (Å); training/test discovery pools: `*_coords`, `*_start_label`, `*_md_steps`, `*_reached`, `*_cycles` |
| `reference.npz` | 300 held-out configurations: `coords`, `n_a`, `n_b`, `n_open`, `steps`, `stage` |
| `reference_enriched.npz` | 150 more from the φ window 90–165°, 100 shots each |
| `refreshed.npz` | 24 TS configurations shot with velocities redrawn every 20 / 200 fs |
| `swarm_starts.npy` | the 600 fixed starts of the M2 lag scan |

Load the reference with `m2_study._load_reference(Path(this_dir))`; pass this directory as
`--reference` to `m3b_loop.py`.
