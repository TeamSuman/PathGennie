# Refiner comparison on the Müller-Brown surface

`compare_refiners.py` starts the two string refiners of `pathrefinement.string` from the same straight line between
the two main minima and reports the force calls each needs to come within a tolerance of the minimum-energy path.
It needs NumPy only (Matplotlib for `--plot`).

```bash
python compare_refiners.py --seeds 4 --plot refiners.png
```

Measured, every force call counted, end images not sampled (4 seeds, 20 images, kT = 1, main barrier about 10 kT, tolerance 0.05):

| refiner | seeds reaching the tolerance | median calls to tolerance | final distance |
|---|---|---|---|
| mean-force string | 4/4 | 86 400 | 0.023 |
| swarm string | 4/4 | 395 500 | 0.039 |

The swarm drift is taken per trajectory (end minus start), as in Pan, Sezer and Roux (2008). The final distance is
not a quality ranking: about 0.013 of it is the bias of the restraint (the string follows the free energy smoothed
over the window) plus the chord error of 20 images. The reference is a 400-image zero-temperature string.

See [String refiners](../../docs/string-refiners.md) for the methods, the choice of parameters and the comparison
with the walker protocol on molecular systems.

![Refined paths on the Müller-Brown surface](refiners.png)
