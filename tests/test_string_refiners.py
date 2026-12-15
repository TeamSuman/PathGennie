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
    res = MeanForceString(s.restrained_mean, n_steps=300, n_iterations=300, tol=0.02, window=10).run(straight())
    assert res.converged and res.n_iterations < 300
    assert path_distance(res.path, reference()) < 0.06            # it stopped on the path, not on the way to it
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
        SwarmString(lambda *a: ((np.zeros((3, 2)), np.zeros((3, 2))), None), n_equil=1, n_swarm=1, swarm_size=4,
                    n_iterations=1).run(straight(5))
    with pytest.raises(ValueError):                                       # the old contract (end CVs only) is refused
        SwarmString(lambda *a: (np.zeros((4, 2)), None), n_equil=1, n_swarm=1, swarm_size=4, n_iterations=1).run(straight(5))


# ------------------------------------------------- review of 13 Dec 2026: stricter checks
def exact_valley(k=200.0):
    """Noise-free mean-force sampler on the valley potential: mean - center = -grad / k."""
    def sample(image, center, n_steps, state):
        return center - grad(center) / k, None
    return sample


def test_update_is_perpendicular_to_the_path_for_interior_images():
    p = reparametrize(np.stack([np.linspace(-1, 1, 11), 0.3 * np.sin(np.linspace(0, 3, 11))], axis=1))
    mf = MeanForceString(lambda i, c, n, s: (c + np.array([0.05, 0.02]), None), n_steps=1, project=True)
    new, calls = mf._step(p, [None] * 11)
    d, t = new - p, tangents(p)
    assert np.allclose(np.sum(d[1:-1] * t[1:-1], axis=1), 0.0, atol=1e-12)
    assert np.linalg.norm(d[1:-1], axis=1).max() > 1e-3                 # and it did move
    assert np.all(d[0] == 0.0) and np.all(d[-1] == 0.0) and calls == 9
    # swarm: the drift is end minus START of each trajectory; the offset of the starts from the centre must not enter
    def swarm(i, c, a, b, n, s):
        starts = np.tile(c + np.array([0.3, -0.2]), (n, 1))
        return (starts, starts + np.array([0.05, 0.02])), None

    sw = SwarmString(swarm, 1, 1, 4)
    new, _ = sw._step(p, [None] * 11)
    assert np.allclose(new[1:-1] - p[1:-1], [0.05, 0.02])               # project=False keeps the full drift
    new, _ = SwarmString(swarm, 1, 1, 4, gain=2.0, project=True)._step(p, [None] * 11)
    assert np.allclose(np.sum((new - p)[1:-1] * t[1:-1], axis=1), 0.0, atol=1e-12)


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


# ------------------------------------------------- Fable reviews of 13 Dec 2026
def test_stopping_rule_does_not_fire_while_the_path_still_drifts():
    """A stiff restraint makes every step small; that alone must not count as converged."""
    res = MeanForceString(exact_valley(k=2000.0), n_steps=1, n_iterations=60, tol=0.005).run(straight())
    assert not res.converged and path_distance(res.path, reference()) > 0.2
    with pytest.raises(ValueError):
        MeanForceString(exact_valley(), n_steps=1, window=1)


def test_unprojected_update_settles_with_many_images_and_images_are_equally_spaced():
    """Default project=False: noise-free, 60 images, the displacement decays to zero (the projected one does not)."""
    res = MeanForceString(exact_valley(), n_steps=1, n_iterations=4000).run(straight(60))
    assert res.displacement[-1] < 1e-9
    seg = np.linalg.norm(np.diff(res.path, axis=0), axis=1)
    assert np.allclose(seg, seg.mean(), rtol=1e-3)
    assert path_distance(res.path, reference()) < 0.02


def test_average_and_smoothing_are_applied():
    s = sampler(21)
    res = MeanForceString(s.restrained_mean, n_steps=50, n_iterations=20, average=True).run(straight())
    assert np.allclose(res.path, reparametrize(np.mean(res.history[10:], axis=0)))
    assert not np.allclose(res.path, res.history[-1])
    zig = straight(9).copy(); zig[1:-1:2, 1] += 0.2
    still = lambda i, c, n, st: (c, None)                                 # noqa: E731  (no force: only smoothing acts)
    rough = MeanForceString(still, n_steps=1, n_iterations=1).run(zig).path
    smooth = MeanForceString(still, n_steps=1, n_iterations=1, smoothing=0.5).run(zig).path
    assert np.abs(smooth[:, 1]).max() < 0.6 * np.abs(rough[:, 1]).max()


def test_metric_is_scaled_to_its_largest_eigenvalue_and_must_be_positive():
    mf = MeanForceString(lambda i, c, n, s: (c + np.array([0.1, 0.1]), None, {"metric": np.diag([4.0, 100.0])}), n_steps=1)
    d, _, _ = mf._displacement(1, np.zeros(2), None)
    assert np.allclose(d, [0.004, 0.1])
    bad = MeanForceString(lambda i, c, n, s: (c, None, {"metric": np.zeros((2, 2))}), n_steps=1, n_iterations=1)
    with pytest.raises(ValueError):
        bad.run(straight(5))


def test_langevin_sampler_samples_the_restrained_distribution():
    """Flat potential, scaled CVs: the window mean is the centre and the CV variance is kT / k."""
    flat = lambda z: np.zeros_like(z)                                     # noqa: E731
    s = LangevinSampler(flat, n_dim=2, kT=0.5, dt=0.01, friction=3.0, k=100.0, seed=5, cv_scale=[1.0, 3.0], skip_fraction=0.0)
    c = np.array([0.3, -1.2]); state = None; means = []; sq = []
    for _ in range(40):
        mean, state, _ = s.restrained_mean(0, c, 500, state)
        means.append(mean); sq.append((np.array([1.0, 3.0]) * state[0] - c) ** 2)
    assert np.allclose(np.mean(means, axis=0), c, atol=0.02)
    (starts, ends), _, _ = s.swarm(0, c, 4000, 1, 200, state)
    assert np.allclose(starts.var(axis=0), 0.5 / 100.0, rtol=0.35)        # kT / k in CV units, both CVs


def test_swarm_members_start_apart_with_thermal_velocities():
    flat = lambda z: np.zeros_like(z)                                     # noqa: E731
    s = LangevinSampler(flat, n_dim=2, kT=0.5, dt=0.01, friction=1e-9, k=100.0, seed=6)
    (starts, ends), _, info = s.swarm(0, np.zeros(2), 2000, 10, 400, None)
    assert len({tuple(np.round(x, 12)) for x in starts}) == 400            # distinct start configurations
    disp = ends - starts                                                  # ballistic: variance kT (n dt)^2
    assert np.allclose(disp.var(axis=0), 0.5 * (10 * 0.01) ** 2, rtol=0.25)
    assert abs(disp.mean()) < 0.01 and info["calls"] == 1 + 2000 + 400 * 10


def test_periodic_swarm_and_periodic_path_distance():
    period = [2 * np.pi, None]
    xs = np.linspace(2.6, 3.8, 13)

    def swarm(image, center, n_equil, n_swarm, size, state):              # trajectories that cross the boundary
        start = np.array([center[0], center[1]])
        end = np.array([center[0], center[1] + 0.5 * (np.sin(center[0]) - center[1])])
        w = lambda v: np.array([(v[0] + np.pi) % (2 * np.pi) - np.pi, v[1]])   # noqa: E731
        return (np.tile(w(start), (size, 1)) - [2 * np.pi, 0.0], np.tile(w(end), (size, 1))), None

    start = np.stack([xs, np.zeros(13)], axis=1); start[[0, -1], 1] = np.sin(xs[[0, -1]])
    ref = np.stack([np.linspace(2.6, 3.8, 200), np.sin(np.linspace(2.6, 3.8, 200))], axis=1)
    good = SwarmString(swarm, 1, 1, 3, n_iterations=60, period=period).run(start)
    assert path_distance(good.path, ref) < 0.01
    bad = SwarmString(swarm, 1, 1, 3, n_iterations=3).run(start)
    assert path_distance(bad.path, ref) > 1.0
    shifted = good.path + [2 * np.pi, 0.0]
    assert path_distance(shifted, ref) > 5.0 and path_distance(shifted, ref, period=period) < 0.01


def test_continued_run_counts_calls_from_zero():
    s = sampler(8)
    mf = MeanForceString(s.restrained_mean, n_steps=10, n_iterations=5)
    first = mf.run(straight()); second = mf.run(first.path, states=first.states)
    assert first.total_calls == 13 * 51 and second.total_calls == 13 * 50 and s.calls == 13 * 101


def test_drift_ratio_separates_a_steady_drift_from_fluctuation():
    """Same small net movement per window: a steady drift does not stop the run, a back-and-forth motion does."""
    step = np.array([0.0, 1e-4])
    drift = lambda i, c, n, s: (c + step, None)                           # noqa: E731
    flip = lambda i, c, n, s: (c + (step if (s or 0) % 2 == 0 else -step) * 5, (s or 0) + 1)   # noqa: E731
    kw = dict(n_steps=1, n_iterations=40, tol=0.01, window=10)
    assert not MeanForceString(drift, **kw).run(straight()).converged     # net == travelled: ratio 1 > 0.5
    assert MeanForceString(drift, drift_ratio=1.5, **kw).run(straight()).converged
    res = MeanForceString(flip, **kw).run(straight())
    assert res.converged and res.n_iterations == 10


def test_call_count_falls_back_to_integration_steps_without_info():
    m = len(straight()) - 2                                               # interior images; the ends are not sampled
    mf = MeanForceString(lambda i, c, n, s: (c, None), n_steps=7, n_iterations=3).run(straight())
    assert mf.calls == [7 * m, 14 * m, 21 * m]
    sw = SwarmString(lambda i, c, a, b, n, s: ((np.tile(c, (n, 1)), np.tile(c, (n, 1))), None), n_equil=5, n_swarm=3,
                     swarm_size=4, n_iterations=2).run(straight())
    assert sw.calls == [(5 + 4 * 3) * m, 2 * (5 + 4 * 3) * m]
    told = MeanForceString(lambda i, c, n, s: (c, None, {"calls": 9}), n_steps=7, n_iterations=1).run(straight())
    assert told.total_calls == 9 * m
