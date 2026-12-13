"""Tests for pathrefinement.string: geometry helpers, MeanForceString, SwarmString."""

import numpy as np
import pytest

from pathrefinement.string import (
    LangevinSampler,
    MeanForceString,
    StringResult,
    SwarmString,
    path_distance,
    perpendicular,
    reparametrize,
    tangents,
)


# A 2-D valley whose minimum free-energy path is the parabola y = x**2 - 1 from (-1, 0) to (1, 0):
# V = (x**2 - 1)**2 + 10 (y - (x**2 - 1))**2. The barrier at x = 0 is 1 (kT = 0.1 -> 10 kT).
def grad(z):
    x, y = z[..., 0], z[..., 1]
    c = y - (x * x - 1.0)
    return np.stack([4.0 * x * (x * x - 1.0) - 40.0 * c * x, 20.0 * c], axis=-1)


def reference(n=200):
    x = np.linspace(-1.0, 1.0, n)
    return np.stack([x, x * x - 1.0], axis=1)


def straight(n=15):
    return np.linspace([-1.0, 0.0], [1.0, 0.0], n)


def sampler(seed):
    return LangevinSampler(grad, n_dim=2, kT=0.1, dt=0.02, friction=2.0, k=200.0, seed=seed)


# --------------------------------------------------------------------- geometry
def test_reparametrize_equal_arc_and_fixed_ends():
    p = np.array([[0.0, 0.0], [0.1, 0.0], [1.0, 0.0], [1.0, 2.0]])
    q = reparametrize(p, 7)
    seg = np.linalg.norm(np.diff(q, axis=0), axis=1)
    assert q.shape == (7, 2)
    assert np.allclose(q[0], p[0]) and np.allclose(q[-1], p[-1])
    assert np.allclose(seg, seg[0], rtol=0.05)


def test_reparametrize_rejects_bad_input():
    with pytest.raises(ValueError):
        reparametrize(np.zeros((1, 2)))
    with pytest.raises(ValueError):
        reparametrize(np.zeros((4, 2)))


def test_tangents_unit_and_perpendicular_removes_tangent():
    p = reference(21)
    t = tangents(p)
    assert np.allclose(np.linalg.norm(t, axis=1), 1.0)
    d = np.random.default_rng(0).normal(size=p.shape)
    o = perpendicular(d, p)
    assert np.allclose(np.sum(o[1:-1] * t[1:-1], axis=1), 0.0, atol=1e-12)
    assert np.all(o[0] == 0.0) and np.all(o[-1] == 0.0)


def test_path_distance_zero_on_itself_and_symmetric():
    r = reference(50)
    assert path_distance(r, r) < 1e-3
    a, b = straight(20), reference(40)
    assert path_distance(a, b) == pytest.approx(path_distance(b, a), rel=0.2)
    assert path_distance(a, b) > 0.3


# --------------------------------------------------------------------- refiners
def test_mean_force_string_reaches_the_valley():
    s = sampler(1)
    res = MeanForceString(s.restrained_mean, n_steps=300, n_iterations=40, average=True).run(straight())
    assert isinstance(res, StringResult)
    assert path_distance(straight(), reference()) > 0.5
    assert path_distance(res.path, reference()) < 0.06
    assert res.total_calls == 40 * 15 * 300 == s.calls
    assert np.allclose(res.path[0], [-1.0, 0.0]) and np.allclose(res.path[-1], [1.0, 0.0])


def test_swarm_string_reaches_the_valley():
    s = sampler(2)
    res = SwarmString(s.swarm, n_equil=100, n_swarm=10, swarm_size=16, n_iterations=60, average=True).run(straight())
    assert path_distance(res.path, reference()) < 0.08
    assert res.total_calls == 60 * 15 * (100 + 16 * 10) == s.calls


def test_stops_on_tolerance_and_on_budget():
    s = sampler(3)
    res = MeanForceString(s.restrained_mean, n_steps=300, n_iterations=200, tol=0.02, patience=3).run(straight())
    assert res.converged and res.n_iterations < 200
    s = sampler(4)
    res = MeanForceString(s.restrained_mean, n_steps=100, n_iterations=200, max_calls=6000).run(straight())
    assert not res.converged and res.n_iterations == 4 and res.total_calls == 6000


def test_continue_from_states_and_callback():
    s = sampler(5)
    seen = []
    mf = MeanForceString(s.restrained_mean, n_steps=200, n_iterations=10, callback=lambda it, p, c: seen.append((it, c)))
    first = mf.run(straight())
    second = mf.run(first.path, states=first.states)
    assert [it for it, _ in seen] == list(range(10)) * 2
    assert all(st is not None for st in second.states)
    assert path_distance(second.path, reference()) < path_distance(straight(), reference())


def test_same_seed_same_path():
    a = MeanForceString(sampler(7).restrained_mean, n_steps=100, n_iterations=5).run(straight())
    b = MeanForceString(sampler(7).restrained_mean, n_steps=100, n_iterations=5).run(straight())
    assert np.array_equal(a.path, b.path)


def test_custom_sampler_contract_and_validation():
    # a deterministic "sampler": the window mean is the valley point with the same x
    def exact(image, center, n_steps, state):
        return np.array([center[0], center[0] ** 2 - 1.0]), None

    res = MeanForceString(exact, n_steps=1, n_iterations=30).run(straight(21))
    assert path_distance(res.path, reference()) < 0.02

    with pytest.raises(ValueError):
        MeanForceString(exact, n_steps=0)
    with pytest.raises(ValueError):
        MeanForceString(exact, n_steps=1, gain=0.0)
    with pytest.raises(ValueError):
        MeanForceString(exact, n_steps=1).run(straight(2))
    with pytest.raises(ValueError):
        MeanForceString(exact, n_steps=1).run(straight(5), states=[None] * 4)
    with pytest.raises(ValueError):
        SwarmString(lambda *a: (np.zeros((3, 2)), None), n_equil=1, n_swarm=1, swarm_size=4, n_iterations=1).run(straight(5))
