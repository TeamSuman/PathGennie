# String refiners and how they compare

`pathrefinement.string` adds two established refiners next to the walker protocol of
[`PathRefiner`](path-refinement.md). All three take a rough path in collective-variable (CV) space, for example a
PathGennie path, and move it towards the minimum free-energy path (MFEP).

| refiner | class | idea | reference |
|---|---|---|---|
| walker protocol (default) | `PathRefiner` | PathGennie walkers along a path CV, then a principal-curve consensus | this package |
| mean-force string | `MeanForceString` | restrained sampling at each image; each image moves along M·(window mean − image), M the metric tensor of the CVs | Rosta et al., JACS 133, 8934 (2011); Maragliano et al., JCP 125, 024106 (2006) |
| swarm string | `SwarmString` | short free trajectories from each restrained image; each image moves by the mean drift of its trajectories (end minus start) | Pan, Sezer, Roux, JPCB 112, 3432 (2008) |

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
    """Run n_steps restrained to `center` from `state` (None the first time).
    Return (mean CV, new state, {"metric": M, "calls": force calls spent})."""
    ...

def swarm(image, center, n_equil, n_swarm, swarm_size, state):
    """n_equil restrained steps, then swarm_size free runs of n_swarm steps.
    Return ((start CVs, end CVs), state, {"calls": force calls spent}), each array [swarm_size, n_cv]."""
    ...
```

`run(path, states=result.states)` continues an earlier refinement (its call count starts from zero again).
`max_calls` sets a force-call budget; it is tested after each iteration, so it can be exceeded by one iteration.
Returned paths are continuous: periodic CVs are not wrapped back into the primary interval
(`path_distance(a, b, period=...)` compares such paths).

**Stopping rule.** With `tol`, the run stops once the path has moved by less than `tol` in total over the last
`window` iterations (default 10) and that net movement is below `drift_ratio` (default 0.5) of the distance
travelled, that is, once it fluctuates instead of drifting. The size of a single step is not a test: it scales with
gain / (restraint stiffness), so it is small far from the MFEP too. A drift slower than the sampling noise over
`window` iterations is not seen; when in doubt, run a fixed number of iterations and look at `result.history`.

**Projection.** By default the update is not projected perpendicular to the path (`project=False`): the
reparametrisation already removes motion along the path (the simplified string of E, Ren and Vanden-Eijnden,
J. Chem. Phys. 126, 164103 (2007)). With central-difference tangents the projected update does not settle beyond
about 20 images (measured without noise on the example surface: residual displacement 2 to 6 × 10⁻³ at 40 and 60
images, against 10⁻¹⁶ unprojected).

## The metric tensor (read this for distances, angles and mixed units)

The MFEP is defined with the metric tensor of the CVs, `M_ab = Σ_i (1/m_i) (∂cv_a/∂x_i)(∂cv_b/∂x_i)` (Maragliano
et al. 2006). The swarm drift contains `M` through the dynamics, provided it is measured per trajectory (end minus
start). The mean-force string needs it from the sampler, as the window average in `info["metric"]`. Without it the
update follows the plain gradient in CV space: the path still passes through the same minima and saddles (they do
not depend on `M`), but its route between them differs. For Cartesian CVs of atoms with equal masses `M` is the
identity and can be left out. Only the direction of `M` is used (it is scaled to unit largest eigenvalue); raise
`gain` when the eigenvalues are very unequal.

What holds exactly and what does not, at finite temperature:

- The mean-force fixed point is the MFEP of the free energy smoothed by the restraint (a Gaussian of variance
  kT / k per CV). On the example surface this bias is about 0.013 at kT = 1, k = 300 and 0.005 at k = 1000.
- The swarm drift is, to leading order, `-τ M ∇F` plus a `kT div M` term and inertial corrections. The MFEP of
  Maragliano et al. has no `kT div M` term, so with a position-dependent `M` (distances, angles) the two refiners
  agree only up to terms of order kT. Nothing in this package tests a position-dependent metric yet: the built-in
  sampler has a constant one.

## Periodic CVs, end images, cost

- `period=[2 * np.pi, None]` marks periodic CVs (dihedrals). Displacements use the minimum image and the path is kept
  continuous internally, so a `center` can lie outside the primary interval: the sampler wraps it, and averages
  periodic CVs relative to the centre.
- `fixed_ends=True` (default) neither samples nor moves the two end images. `fixed_ends=False` samples them and lets
  them relax into their basins.
- Cost is counted in force calls. If the sampler reports `info["calls"]` that number is used; otherwise integration
  steps are counted. An MD engine usually spends one extra force call per started run, which matters for swarms of
  a few steps: report it.

## Choosing parameters

- **Restraint stiffness.** The window spread must be well below the image spacing. With a soft restraint the windows
  slide into the basins and the path cuts the corner of the MFEP. A very stiff restraint is safe but slow, because
  each image moves by (mean force) / (force constant) per iteration.
- **Tolerance.** The converged path keeps fluctuating by the sampling noise of the window means. Use `average=True`
  and a `tol` of the order of that noise over `window` iterations (see the stopping rule above).
- **Swarm length.** The drift grows with `n_swarm`, so very short swarms give a small, noisy step; `n_swarm` must
  still be short enough that the drift is local (ten to a few tens of steps). `gain > 1` lengthens the step and
  amplifies its noise equally.
- **Swarm starts.** The start configurations come from the restrained run and are correlated when `n_equil` is short
  (in the example 16 starts are worth about 4 independent ones). This adds noise, not bias; lengthen `n_equil` to
  reduce it.

## Measured comparison

Cost is counted in force calls. "Reference" is the exact MFEP on the model surfaces and the optimised saddle on the
molecular system.

| system | walker protocol | mean-force string | swarm string | surface-accelerated string (external, ndfes) |
|---|---|---|---|---|
| three 2-D model surfaces at kT = 1, 24 seeds each, threshold 0.02 from the exact MFEP | reaches it in 0 / 0 / 8 seeds (only from the mildest start on one surface, 247 000 calls) | 24 / 24 / 24 seeds, 31 000–533 000 calls (stiff restraint) | not measured (see below) | 24 / 23 / 21 seeds, 50 000–137 000 calls |
| Br⁻ + t-BuCl, PM6, four generated seeds (E2, HCl elimination, two SN2) | 176 000, 497 000 and 1.06 million calls; one seed fails | all four pass at 72 800 calls | not run | 442 000 calls; path geometry equally close to the saddles |
| Müller-Brown example in this repository (4 seeds, tolerance 0.05) | not run | 4/4, 86 400 calls | 4/4, 395 500 calls | not run |

The first two rows are from the group's PathGennie QM/MM benchmark of December 2026, run with research scripts, not
with this module; the last row is reproduced by `examples/refinement_comparison/` and counts every force call.
Caveats on the first two rows:

- **Swarm string.** The benchmark's "swarm" arms took the drift from the image centre, not per trajectory. For short
  swarms that step is mostly the offset of the restrained window, i.e. a mean-force step, so those arms were a hybrid
  and are not quoted here. The swarm string of this module follows Pan et al. (end minus start).
- **Call counting.** The benchmark counted integration steps; a started run costs one more force call (under 1 % for
  the mean-force arms).
- **Metric tensor.** The model surfaces use Cartesian CVs with unit masses, where `M` is the identity. The molecular
  row used bond distances without `M`: the reported test there is the saddle (geometry and energy), which does not
  depend on `M`; the route between stationary points was not compared with a metric-corrected string.
- **End images.** The benchmark sampled the fixed end images as well (about 10 % of the calls).

**Reading.** On these systems the mean-force string reaches the reference from every seed at the lowest cost. In the
example the swarm string needs four to five times its force calls for the same tolerance: the drift of a short free
trajectory is small, so more iterations are needed. The example's final distances (0.023 and 0.039) are not a
quality ranking: about 0.013 of each is the restraint-smoothing bias and the chord error of 20 images, and four seeds
give noisy medians. Both need a restraint stiff enough to hold each window on its
image: with a softer restraint the mean-force string reached the threshold in only 5 / 6 / 0 seeds.

The walker protocol needs no restraint set-up and works directly on a generated path, but costs more calls. The
surface-accelerated string (Giese et al., JCTC 2024; FE-ToolKit `ndfes`) also returns the free-energy profile and is
worth its set-up when that profile is needed anyway. A good seed still matters: all refiners converge to the channel
their seed lies in.
