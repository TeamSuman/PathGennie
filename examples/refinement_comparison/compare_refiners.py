"""Compare the string refiners of ``pathrefinement.string`` on the Mueller-Brown surface.

Starts both refiners from the same straight line between the two main minima and reports, per refiner, the force
calls needed to bring the path within a tolerance of the minimum-energy path, and the final distance. Needs NumPy
only (Matplotlib for the optional figure).

    python compare_refiners.py [--seeds 4] [--plot refiners.png]
"""
import argparse

import numpy as np

from pathrefinement.string import LangevinSampler, MeanForceString, SwarmString, path_distance, reparametrize

A = np.array([-200.0, -100.0, -170.0, 15.0]); a = np.array([-1.0, -1.0, -6.5, 0.7]); b = np.array([0.0, 0.0, 11.0, 0.6])
c = np.array([-10.0, -10.0, -6.5, 0.7]); X0 = np.array([1.0, 0.0, -0.5, -1.0]); Y0 = np.array([0.0, 0.5, 1.5, 1.0])
SCALE = 0.1                       # with kT = 1 the main barrier is about 10 kT
MIN_A, MIN_B = np.array([-0.558, 1.442]), np.array([0.623, 0.028])


def gradient(z):
    x, y = z[..., 0, None] - X0, z[..., 1, None] - Y0
    e = A * np.exp(a * x * x + b * x * y + c * y * y)
    return SCALE * np.stack([(e * (2 * a * x + b * y)).sum(-1), (e * (b * x + 2 * c * y)).sum(-1)], axis=-1)


def reference(n=400, steps=60000, h=5e-5):
    """Minimum-energy path by a zero-temperature simplified string: steepest descent + reparametrisation, without
    projection (a projected update with central-difference tangents leaves wiggles at this many images)."""
    p = np.linspace(MIN_A, MIN_B, n)
    for _ in range(steps):
        p = reparametrize(p - h / SCALE * gradient(p))
    return p


def calls_to(result, ref, tol):
    for path, calls in zip(result.history, result.calls):
        if path_distance(path, ref) < tol:
            return calls
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=4); ap.add_argument("--images", type=int, default=20)
    ap.add_argument("--tol", type=float, default=0.05); ap.add_argument("--plot", default=None)
    args = ap.parse_args()
    ref = reference(); start = np.linspace(MIN_A, MIN_B, args.images)
    print(f"start distance to the reference path: {path_distance(start, ref):.3f}")
    arms = {
        "mean-force string": lambda s: MeanForceString(s.restrained_mean, n_steps=200, n_iterations=150, average=True),
        "swarm string": lambda s: SwarmString(s.swarm, n_equil=100, n_swarm=10, swarm_size=16, n_iterations=150, average=True),
    }
    rows, last = [], {}
    for name, make in arms.items():
        cost, dist = [], []
        for seed in range(args.seeds):
            s = LangevinSampler(gradient, n_dim=2, kT=1.0, dt=0.005, friction=5.0, k=300.0, seed=seed)
            res = make(s).run(start); cost.append(calls_to(res, ref, args.tol)); dist.append(path_distance(res.path, ref))
            last[name] = res
        ok = [x for x in cost if x is not None]
        rows.append((name, len(ok), np.median(ok) if ok else float("nan"), float(np.median(dist)), res.total_calls))
    print(f"\n{'refiner':20s} {'reached':>8s} {'calls to tol':>13s} {'final distance':>15s} {'total calls':>12s}")
    for name, n_ok, med, d, tot in rows:
        print(f"{name:20s} {n_ok:>4d}/{args.seeds:<3d} {med:>13.0f} {d:>15.4f} {tot:>12d}")
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        gx, gy = np.meshgrid(np.linspace(-1.5, 1.1, 200), np.linspace(-0.4, 2.0, 200)); z = np.stack([gx, gy], -1)
        x, y = z[..., 0, None] - X0, z[..., 1, None] - Y0; v = SCALE * (A * np.exp(a * x * x + b * x * y + c * y * y)).sum(-1)
        fig, ax = plt.subplots(figsize=(5.2, 4.4), constrained_layout=True)
        ax.contourf(gx, gy, np.minimum(v, 2.0), levels=24, cmap="Blues_r")
        ax.plot(*start.T, color="0.4", ls=":", label="start"); ax.plot(*ref.T, color="k", lw=1, label="reference path")
        for (name, res), col in zip(last.items(), ("#f47230", "#00b894")):
            ax.plot(*res.path.T, "o-", ms=3, lw=1.2, color=col, label=name)
        ax.set(xlabel="x", ylabel="y"); ax.legend(frameon=False, fontsize=8); fig.savefig(args.plot, dpi=200)
        print("wrote", args.plot)


if __name__ == "__main__":
    main()
