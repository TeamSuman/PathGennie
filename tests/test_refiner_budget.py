"""PG-001: optional cost controls of PathRefiner (budget, walker cap, stall drop)."""

import numpy as np
import pytest

pytest.importorskip("openmm")

from pathrefinement.potentials import MullerBrownPotential  # noqa: E402
from pathrefinement.refiner import (  # noqa: E402
    PathRefinementConfig,
    PathRefiner,
    _run_single_trajectory,
    _run_walker,
)
from pathrefinement.pathcv import PathCV  # noqa: E402


@pytest.fixture(autouse=True)
def _seeded_walkers(monkeypatch):
    """The stock walker leaves PathGennie's driver unseeded; seed it so runs compare."""
    import pathgennie.backends.openmm as omm

    real = omm.PathGennieMD

    def seeded(*a, **kw):
        kw.setdefault("seed", 1234)
        return real(*a, **kw)

    monkeypatch.setattr(omm, "PathGennieMD", seeded)


CYCLE = 3 * 2 + 4  # max_trial * tau1 + tau2 of _cfg()


def _cfg(**kw):
    base = dict(n_iterations=2, n_trajectories=3, pathgennie_tau1=2, pathgennie_tau2=4,
                pathgennie_max_trial=3, pathgennie_max_cycle=40, pathgennie_tol_target=0.0,
                nn_epochs=30, nn_hidden_dim=8, nn_backend="numpy", verbosity=0, seed=3)
    base.update(kw)
    return PathRefinementConfig(**base)


def _path():
    # Walkers start at the first node and are asked to reach the far end (s = 1).
    mb = MullerBrownPotential()
    names = list(mb.minima)
    a, b = mb.minima[names[0]], mb.minima[names[-1]]
    return np.linspace(a, b, 10), mb


def _walker_args(cfg, cap=None):
    path, mb = _path()
    cv = PathCV(path[:, None, :], enforce_equidistance=False, normalize_output=True)
    from pathrefinement.refiner import _default_feature_fn
    args = (mb, cfg, cv, path[0], 5, _default_feature_fn)
    return args if cap is None else args + (cap,)


def test_defaults_are_off_and_behaviour_unchanged():
    cfg = _cfg()
    assert (cfg.max_total_evals, cfg.max_walker_evals, cfg.stall_steps) == (None, None, None)
    # The legacy entry point returns the same trajectory as the new counted walker.
    legacy = _run_single_trajectory(_walker_args(cfg))
    traj, n_evals, stalled = _run_walker(_walker_args(cfg))
    np.testing.assert_allclose(legacy, traj)
    assert n_evals > 0 and not stalled
    # Caps that never bind change nothing.
    big = _cfg(max_walker_evals=10**9, stall_steps=10**9)
    traj2, n2, _ = _run_walker(_walker_args(big))
    np.testing.assert_allclose(traj, traj2)
    assert n2 == n_evals

    path, mb = _path()
    r1 = PathRefiner(mb, _cfg()).refine(path)
    r2 = PathRefiner(mb, _cfg(max_total_evals=10**12)).refine(path)
    np.testing.assert_allclose(r1.refined_path, r2.refined_path)
    assert not r1.budget_hit and not r2.budget_hit
    assert r1.n_evals == r2.n_evals > 0 and r1.n_walkers_stalled == 0


def test_total_budget_is_respected_and_flagged():
    path, mb = _path()
    free = PathRefiner(mb, _cfg()).refine(path)
    budget = free.n_evals // 3
    res = PathRefiner(mb, _cfg(max_total_evals=budget)).refine(path)
    assert res.budget_hit
    assert 0 < res.n_evals <= budget
    assert res.refined_path.shape == path.shape and np.all(np.isfinite(res.refined_path))


def test_budget_smaller_than_one_cycle_runs_nothing():
    path, mb = _path()
    res = PathRefiner(mb, _cfg(max_total_evals=CYCLE - 1)).refine(path)
    assert res.budget_hit and res.n_evals == 0
    np.testing.assert_allclose(res.refined_path, path)


def test_per_walker_cap_is_respected():
    cfg = _cfg(max_walker_evals=2 * CYCLE)
    traj, n_evals, _ = _run_walker(_walker_args(cfg))
    assert 0 < n_evals <= 2 * CYCLE
    # explicit per-call cap (as given by the total-budget logic) wins when smaller
    _, n_small, _ = _run_walker(_walker_args(_cfg(), cap=CYCLE))
    assert 0 < n_small <= CYCLE
    # a cap below one cycle starts nothing
    assert _run_walker(_walker_args(_cfg(), cap=CYCLE - 1)) == (None, 0, False)


def test_stalled_walkers_are_dropped():
    # stall_tol larger than any possible gain in s: after the first cycle nothing
    # counts as progress, so the walker is dropped after stall_steps steps.
    cfg = _cfg(stall_steps=CYCLE, stall_tol=10.0)
    traj, n_evals, stalled = _run_walker(_walker_args(cfg))
    assert stalled and traj is None
    assert n_evals <= 3 * CYCLE
    path, mb = _path()
    res = PathRefiner(mb, _cfg(stall_steps=CYCLE, stall_tol=10.0, n_iterations=1)).refine(path)
    assert res.n_walkers_stalled == 3
    np.testing.assert_allclose(res.refined_path, path)  # nothing usable: path unchanged


def test_injected_sampler_budget_between_walkers():
    path, mb = _path()
    calls = []

    def sampler(cv, start, seed):
        calls.append(seed)
        t = np.linspace(0, 1, 12)[:, None]
        return path[0] + t * (path[-1] - path[0]), 1000  # (traj, n_evals)

    cfg = _cfg(n_trajectories=5, n_iterations=1, max_total_evals=2500)
    res = PathRefiner(None, cfg, sampler=sampler).refine(path)
    assert len(calls) == 3 and res.budget_hit and res.n_evals == 3000
