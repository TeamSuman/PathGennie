# String refiners and how they compare

`pathrefinement.string` adds two established refiners next to the walker protocol of
[`PathRefiner`](path-refinement.md). All three take a rough path in collective-variable (CV) space, for example a
PathGennie path, and move it towards the minimum free-energy path (MFEP).

| refiner | class | idea | reference |
|---|---|---|---|
| walker protocol (default) | `PathRefiner` | PathGennie walkers along a path CV, then a principal-curve consensus | this package |
| mean-force string | `MeanForceString` | restrained sampling at each image; each image moves to its window mean | Rosta et al., JACS 133, 8934 (2011); Maragliano et al., JCP 125, 024106 (2006) |
| swarm string | `SwarmString` | short free trajectories from each restrained image; each image moves by the mean drift | Pan, Sezer, Roux, JPCB 112, 3432 (2008) |

Both string refiners need NumPy only and are engine-agnostic: the dynamics are a callable.

## Usage

```python
import numpy as np
from pathrefinement.string import MeanForceString, SwarmString, LangevinSampler

sampler = LangevinSampler(gradient, n_dim=2, kT=1.0, dt=0.005, friction=5.0, k=300.0, seed=0)
start = np.linspace(minimum_a, minimum_b, 20)                 # [n_images, n_cv]

result = MeanForceString(sampler.restrained_mean, n_steps=200, n_iterations=150, average=True).run(start)
result.path          # refined path
result.total_calls   # force calls spent

result = SwarmString(sampler.swarm, n_equil=100, n_swarm=10, swarm_size=16, n_iterations=150, average=True).run(start)
```

With an MD engine, write the sampler yourself:

```python
def restrained_mean(image, center, n_steps, state):
    """Run n_steps restrained to `center` from `state` (None the first time); return (mean CV, new state)."""
    ...

def swarm(image, center, n_equil, n_swarm, swarm_size, state):
    """n_equil restrained steps, then swarm_size free runs of n_swarm steps; return (end CVs [swarm_size, n_cv], state)."""
    ...
```

`run(path, states=result.states)` continues an earlier refinement. `tol` and `patience` stop the run once the mean
image displacement stays below `tol`; `max_calls` sets a force-call budget.

## Choosing parameters

- **Restraint stiffness.** The window spread must be well below the image spacing. With a soft restraint the windows
  slide into the basins and the path cuts the corner of the MFEP. A very stiff restraint is safe but slow, because
  each image moves by (mean force) / (force constant) per iteration.
- **Tolerance.** The converged path keeps fluctuating by the sampling noise of the window means. Stop on a thermal
  tolerance (for example a fraction of the window spread), not on zero displacement, and use `average=True`.
- **Swarm length.** `n_swarm` must be short enough that the drift is still local (a few to a few tens of steps).

## Measured comparison

Cost is counted in force calls. "Reference" is the exact MFEP on the model surfaces and the optimised saddle on the
molecular system.

| system | walker protocol | mean-force string | swarm string | surface-accelerated string (external, ndfes) |
|---|---|---|---|---|
| three 2-D model surfaces at kT = 1, 24 seeds each, threshold 0.02 from the exact MFEP | reaches it in 0 / 0 / 8 seeds (only from the mildest start on one surface, 247 000 calls) | 24 / 24 / 24 seeds, 31 000–533 000 calls (stiff restraint) | 24 / 23 / 24 seeds, 29 000–485 000 calls (5-step swarms); 80-step swarms fail | 24 / 23 / 21 seeds, 50 000–137 000 calls |
| Br⁻ + t-BuCl, PM6, four generated seeds (E2, HCl elimination, two SN2) | 176 000, 497 000 and 1.06 million calls; one seed fails | all four pass at 72 800 calls | not run | 442 000 calls; path geometry equally close to the saddles |
| Müller-Brown example in this repository (4 seeds) | not run | 4/4, 100 000 calls | 4/4, 119 600 calls | not run |

The first two rows are from the group's PathGennie QM/MM benchmark of December 2026 (model surfaces at kT = 1, and a
semi-empirical molecular system); the last row is reproduced by `examples/refinement_comparison/`.

**Reading.** On these systems the mean-force string reaches the reference from every seed, and the swarm string with
short swarms is equivalent to it in cost and accuracy. Both need a restraint stiff enough to hold each window on its
image: with a softer restraint the mean-force string reached the threshold in only 5 / 6 / 0 seeds. The walker protocol needs no restraint set-up and works directly on a generated path, but costs more calls. The
surface-accelerated string (Giese et al., JCTC 2024; FE-ToolKit `ndfes`) also returns the free-energy profile and is
worth its set-up when that profile is needed anyway. A good seed still matters: all refiners converge to the channel
their seed lies in.
