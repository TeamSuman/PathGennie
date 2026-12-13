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
| mean-force string | 4/4 | 82 800 | 0.018 |
| swarm string | 4/4 | 348 700 | 0.033 |

See [String refiners](../../docs/string-refiners.md) for the methods, the choice of parameters and the comparison
with the walker protocol on molecular systems.

![Refined paths on the Müller-Brown surface](refiners.png)
