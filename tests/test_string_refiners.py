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
    unwrap,
    wrap,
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
    assert res.total_calls == s.calls == 13 * (40 * 300 + 1)        # ends not sampled; one start-up call per image
    assert np.allclose(res.path[0], [-1.0, 0.0]) and np.allclose(res.path[-1], [1.0, 0.0])


def test_swarm_string_reaches_the_valley():
    s = sampler(2)
    res = SwarmString(s.swarm, n_equil=100, n_swarm=10, swarm_size=16, n_iterations=60, average=True).run(straight())
    assert path_distance(res.path, reference()) < 0.08
    assert res.total_calls == s.calls == 13 * (60 * (100 + 16 * 10) + 1)


def test_stops_on_tolerance_and_on_budget():
    s = sampler(3)
    res = MeanForceString(s.restrained_mean, n_steps=300, n_iterations=200, tol=0.02, patience=3).run(straight())
    assert res.converged and res.n_iterations < 200
    s = sampler(4)
    res = MeanForceString(s.restrained_mean, n_steps=100, n_iterations=200, max_calls=5000).run(straight())
    assert not res.converged and res.n_iterations == 4 and res.total_calls == 13 * 401


def test_continue_from_states_and_callback():
    s = sampler(5)
    seen = []
    mf = MeanForceString(s.restrained_mean, n_steps=200, n_iterations=10, callback=lambda it, p, c: seen.append((it, c)))
    first = mf.run(straight())
    second = mf.run(first.path, states=first.states)
    assert [it for it, _ in seen] == list(range(10)) * 2
    assert all(st is not None for st in second.states[1:-1]) and second.states[0] is None   # ends are not sampled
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


# ------------------------------------------------- review of 13 Dec 2026: stricter checks
def exact_valley(k=200.0):
    """Noise-free mean-force sampler on the valley potential: mean - center = -grad / k."""
    def sample(image, center, n_steps, state):
        return center - grad(center) / k, None
    return sample


def test_update_is_perpendicular_to_the_path_for_interior_images():
    p = reparametrize(np.stack([np.linspace(-1, 1, 11), 0.3 * np.sin(np.linspace(0, 3, 11))], axis=1))
    mf = MeanForceString(lambda i, c, n, s: (c + np.array([0.05, 0.02]), None), n_steps=1)
    new, calls = mf._step(p, [None] * 11)
    d, t = new - p, tangents(p)
    assert np.allclose(np.sum(d[1:-1] * t[1:-1], axis=1), 0.0, atol=1e-12)
    assert np.linalg.norm(d[1:-1], axis=1).max() > 1e-3                 # and it did move
    assert np.all(d[0] == 0.0) and np.all(d[-1] == 0.0) and calls == 9
    sw = SwarmString(lambda i, c, a, b, n, s: (np.tile(c + np.array([0.05, 0.02]), (n, 1)), None), 1, 1, 4, project=False)
    new, _ = sw._step(p, [None] * 11)
    assert np.allclose(new[1:-1] - p[1:-1], [0.05, 0.02])               # project=False keeps the full drift


def test_fixed_ends_are_not_sampled_and_free_ends_relax():
    seen = []

    def sample(image, center, n_steps, state):
        seen.append(image)
        return exact_valley()(image, center, n_steps, state)

    start = np.linspace([-0.7, 0.3], [0.8, 0.2], 15)                      # ends off the minima at (-1, 0), (1, 0)
    fixed = MeanForceString(sample, n_steps=1, n_iterations=5).run(start)
    assert 0 not in seen and 14 not in seen and fixed.total_calls == 5 * 13
    assert np.allclose(fixed.path[0], start[0]) and np.allclose(fixed.path[-1], start[-1])
    free = MeanForceString(sample, n_steps=1, n_iterations=1500, fixed_ends=False).run(start)
    assert np.allclose(free.path[0], [-1.0, 0.0], atol=0.02) and np.allclose(free.path[-1], [1.0, 0.0], atol=0.02)
    assert free.total_calls == 1500 * 15
    assert path_distance(free.path, reference()) < 0.02


def test_sampler_reported_calls_are_used():
    res = MeanForceString(lambda i, c, n, s: (c, None, {"calls": 7}), n_steps=100, n_iterations=3).run(straight(5))
    assert res.calls == [21, 42, 63]
    with pytest.raises(ValueError):
        MeanForceString(lambda i, c, n, s: c, n_steps=1, n_iterations=1).run(straight(5))


def test_metric_tensor_gives_the_same_path_in_scaled_cvs():
    """In CVs q = (x, 3y) the MFEP is the image of the x-space path only if M = diag(1, 9) enters the update."""
    scale = np.array([1.0, 3.0]); k = 50.0
    # a soft valley, so the metric matters: V = (x^2 - 1)^2 + 1.5 (y - x)^2, minima at (+-1, +-1)
    def g(z):
        x, y = z[..., 0], z[..., 1]
        return np.stack([4.0 * x * (x * x - 1.0) - 3.0 * (y - x), 3.0 * (y - x)], axis=-1)

    def sample_x(image, center, n_steps, state):
        return center - g(center) / k, None

    def sample_q(with_metric):
        def sample(image, center, n_steps, state):
            gq = g(center / scale) / scale                                # dV/dq
            info = {"metric": np.diag(scale ** 2)} if with_metric else {}
            return center - gq / k, None, info
        return sample

    start = np.linspace([-1.0, -1.0], [1.0, 1.0], 25); start[1:-1, 1] += 0.4 * np.sin(np.linspace(0, np.pi, 25))[1:-1]
    ref = MeanForceString(sample_x, n_steps=1, n_iterations=3000).run(start).path * scale
    with_m = MeanForceString(sample_q(True), n_steps=1, n_iterations=6000).run(start * scale).path
    without = MeanForceString(sample_q(False), n_steps=1, n_iterations=6000).run(start * scale).path
    assert path_distance(with_m, ref) < 0.01
    assert path_distance(without, ref) > 5 * path_distance(with_m, ref)

    with pytest.raises(ValueError):
        MeanForceString(lambda i, c, n, s: (c, None, {"metric": np.eye(3)}), n_steps=1, n_iterations=1).run(start)


def test_langevin_sampler_reports_the_metric_and_both_strings_agree_in_scaled_cvs():
    scale = np.array([1.0, 3.0]); ref = reference() * scale; start = straight() * scale
    s = LangevinSampler(grad, n_dim=2, kT=0.1, dt=0.02, friction=2.0, k=200.0, seed=11, cv_scale=scale)
    mean, state, info = s.restrained_mean(3, start[3], 50, None)
    assert np.allclose(info["metric"], np.diag([1.0, 9.0])) and info["calls"] == 51 == s.calls
    mf = MeanForceString(s.restrained_mean, n_steps=300, n_iterations=60, gain=6.0, average=True).run(start)
    s2 = LangevinSampler(grad, n_dim=2, kT=0.1, dt=0.02, friction=2.0, k=200.0, seed=12, cv_scale=scale)
    sw = SwarmString(s2.swarm, n_equil=100, n_swarm=10, swarm_size=16, n_iterations=60, average=True).run(start)
    assert path_distance(mf.path, ref) < 0.1 and path_distance(sw.path, ref) < 0.12
    assert path_distance(mf.path, sw.path) < 0.12


def test_periodic_cvs_cross_the_boundary():
    period = [2 * np.pi, None]
    assert np.allclose(wrap(np.array([3.0 - (-3.0), 0.5]), period), [6.0 - 2 * np.pi, 0.5])
    xs = np.linspace(2.6, 3.8, 13)                                         # continuous x; valley y = sin(x)
    wrapped = np.stack([(xs + np.pi) % (2 * np.pi) - np.pi, np.zeros(13)], axis=1); wrapped[[0, -1], 1] = np.sin(xs[[0, -1]])
    assert np.allclose(unwrap(wrapped, period)[:, 0], xs)

    def sample(image, center, n_steps, state):                            # returns the mean wrapped into (-pi, pi]
        x = center[0]
        mean = np.array([x, center[1] + 0.5 * (np.sin(x) - center[1])])
        mean[0] = (mean[0] + np.pi) % (2 * np.pi) - np.pi
        return mean, None

    ref = np.stack([np.linspace(2.6, 3.8, 200), np.sin(np.linspace(2.6, 3.8, 200))], axis=1)
    good = MeanForceString(sample, n_steps=1, n_iterations=60, period=period).run(wrapped)
    assert path_distance(good.path, ref) < 0.01
    bad = MeanForceString(sample, n_steps=1, n_iterations=60).run(unwrap(wrapped, period))
    assert path_distance(bad.path, ref) > 0.1                              # without the period the wrapped means break it
    with pytest.raises(ValueError):
        wrap(np.zeros(2), [1.0])
