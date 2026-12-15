"""RRT / RRT-Connect search tests on the toy Wolfe-Quapp engine (pure NumPy).

The second half (from ``test_defaults_follow_the_stress_test``) pins the changes of 27 Nov 2026, each of which answers
a defect measured on the Mueller-Brown surface (PathGennie_QMMM/phaseX/TS1_rrt_mb/RESULT_TS1.md)."""

import inspect
import warnings

import numpy as np
import pytest

from pathgennie.core.parallel import SerialExecutor
from pathgennie.core.toy import ToyLangevinEngine, wolfe_quapp_potential
from pathgennie.search import rrt as R
from pathgennie.search.rrt import RRT, rrt_connect


def _xy(coords):
    return np.array([coords[0, 0], coords[0, 1]])


def _x(coords):
    return np.array([coords[0, 0]])


# WQ minima sit near (-1.17, 1.48) and (1.12, -1.48).
BASIN_A = (-1.174, 1.477)
BASIN_B = (1.124, -1.485)
BOX = dict(lower=[-2.0, -2.0], upper=[2.0, 2.0])


def _ends(engine):
    return engine.create_state(BASIN_A), engine.create_state(BASIN_B)


def test_rrt_reaches_target_basin():
    engine = ToyLangevinEngine(dt=0.005, kT=1.0)
    start = engine.create_state(BASIN_A)
    rrt = RRT(engine, _xy, tau1=10, tau2=5, n_expand=8, sigma=0.05, goal_bias=0.2, executor=SerialExecutor(), seed=0, **BOX)
    result = rrt.build(start, target_cv=list(BASIN_B), max_iter=300, goal_tol=0.5)

    assert result.tree_size > 1
    assert result.success, "RRT should reach the opposite basin"
    assert np.linalg.norm(result.path[0].cv - np.array(BASIN_A)) < 0.8
    assert np.linalg.norm(result.path[-1].cv - np.array(BASIN_B)) <= 0.5
    for child in result.path[1:]:
        assert child.parent is not None


def test_rrt_grows_tree_without_target():
    engine = ToyLangevinEngine(dt=0.005, kT=1.0)
    start = engine.create_state(BASIN_A)
    rrt = RRT(engine, _xy, tau1=8, tau2=4, n_expand=6, executor=SerialExecutor(), seed=1, **BOX)
    result = rrt.build(start, target_cv=None, max_iter=40)
    assert result.tree_size == 41  # root + 40 expansions
    cvs = np.stack([n.cv for n in rrt.nodes])
    assert cvs[:, 0].max() - cvs[:, 0].min() > 0.5


def test_rrt_connect_links_two_basins():
    engine = ToyLangevinEngine(dt=0.005, kT=1.0)
    start, goal = _ends(engine)
    result = rrt_connect(engine, _xy, start, goal, x_fn=_xy, executor=SerialExecutor(), seed=2, max_calls=200_000, **BOX)
    assert result.success
    assert len(result.path) >= 2
    assert np.linalg.norm(result.path[0].cv - np.array(BASIN_A)) < 1e-9          # the path runs start -> goal
    assert np.linalg.norm(result.path[-1].cv - np.array(BASIN_B)) < 1e-9


# ---- changes of 27 Nov 2026 -------------------------------------------------------------------------------------
def test_defaults_follow_the_stress_test():
    p = inspect.signature(rrt_connect).parameters
    assert p["n_expand"].default == 2 and p["connect_patience"].default == 1 and p["connect_tol"].default is None
    assert p["tau2"].default * 2 <= p["tau1"].default and p["max_calls"].default is not None


def test_join_is_tested_in_full_coordinates_not_in_the_cv():
    """With a 1-D CV the two trees overlap in the CV long before they meet. The join must be close in x_fn space."""
    engine = ToyLangevinEngine(dt=0.005, kT=1.0)
    start, goal = _ends(engine)
    r = rrt_connect(engine, _x, start, goal, x_fn=_xy, lower=[-2.0], upper=[2.0], connect_tol=0.15,
                    executor=SerialExecutor(), seed=3, max_calls=300_000)
    assert r.success and r.join_gap <= 0.15
    a, b = r.path[r.join_index], r.path[r.join_index + 1]
    assert abs(np.linalg.norm(a.x - b.x) - r.join_gap) < 1e-12


def test_join_without_x_fn_warns_that_it_is_a_cv_distance():
    engine = ToyLangevinEngine(dt=0.005, kT=1.0)
    start, goal = _ends(engine)
    with pytest.warns(RuntimeWarning, match="collective variable"):
        rrt_connect(engine, _xy, start, goal, executor=SerialExecutor(), seed=0, max_calls=500, **BOX)


def test_energy_test_rejects_a_join_across_a_ridge():
    e = lambda c: float(wolfe_quapp_potential(c[0, 0], c[0, 1]))  # noqa: E731
    a = np.array([[BASIN_A[0], BASIN_A[1], 0.0]]); b = np.array([[BASIN_B[0], BASIN_B[1], 0.0]])
    assert R.line_barrier(e, a, b, n_interp=21) > 2.0                 # the straight line A -> B crosses the central maximum
    assert R.line_barrier(e, a, a + 0.01, n_interp=9) < 0.1
    engine = ToyLangevinEngine(dt=0.005, kT=1.0)
    start, goal = _ends(engine)
    r = rrt_connect(engine, _xy, start, goal, x_fn=_xy, connect_tol=10.0, energy_fn=e, join_barrier=2.0, n_interp=21,
                    executor=SerialExecutor(), seed=0, max_calls=2_000, **BOX)
    # a tolerance of 10 accepts the very first pair on distance alone; the energy test must refuse joins over the ridge
    assert (not r.success) or r.join_barrier < 2.0
    assert r.rejected_joins > 0


def test_call_budget_stops_the_search_and_is_reported():
    engine = ToyLangevinEngine(dt=0.005, kT=1.0)
    start, goal = _ends(engine)
    r = rrt_connect(engine, _xy, start, goal, x_fn=_xy, connect_tol=1e-9, tau1=10, tau2=5, n_expand=2,
                    executor=SerialExecutor(), seed=0, max_calls=1_000, **BOX)
    assert not r.success and 1_000 <= r.calls < 1_000 + 2 * 10 + 5 + 1
    assert r.tree_size == 2 + r.calls // 25


def test_tolerance_is_measured_when_not_given():
    engine = ToyLangevinEngine(dt=0.005, kT=1.0)
    start, goal = _ends(engine)
    r = rrt_connect(engine, _xy, start, goal, x_fn=_xy, executor=SerialExecutor(), seed=1, max_calls=200_000, **BOX)
    assert r.success and 0.02 < r.connect_tol < 0.6 and r.join_gap <= r.connect_tol


def test_the_two_trees_have_independent_random_streams(monkeypatch):
    """Before: tree b used seed + 1, so run s shared a stream with run s + 1."""
    from pathgennie.search import rrt as rrt_mod
    seen = []
    init = rrt_mod.RRT.__init__

    def spy(self, *a, **kw):
        seen.append(kw["seed"]); init(self, *a, **kw)

    monkeypatch.setattr(rrt_mod.RRT, "__init__", spy)
    engine = ToyLangevinEngine(dt=0.005, kT=1.0)
    for s in (0, 1):
        start, goal = _ends(engine)
        rrt_connect(engine, _xy, start, goal, x_fn=_xy, connect_tol=1e-9, executor=SerialExecutor(), seed=s, max_calls=300, **BOX)
    first = [np.random.default_rng(q).integers(2 ** 63) for q in seen]   # tree a, b of run 0; tree a, b of run 1
    assert len(seen) == 4 and len(set(first)) == 4                       # with seed, seed + 1 two of them coincide


def test_a_limit_is_required():
    engine = ToyLangevinEngine(dt=0.005, kT=1.0)
    start, goal = _ends(engine)
    with pytest.raises(ValueError):
        rrt_connect(engine, _xy, start, goal, x_fn=_xy, executor=SerialExecutor(), seed=0, max_calls=None, **BOX)


def test_roots_within_the_tolerance_join_without_any_extension():
    engine = ToyLangevinEngine(dt=0.005, kT=1.0)
    start, _ = _ends(engine)
    near = engine.create_handle(engine.get_coords(start) + 0.01)
    r = rrt_connect(engine, _xy, start, near, x_fn=_xy, connect_tol=0.1, executor=SerialExecutor(), seed=0, max_calls=10_000, **BOX)
    assert r.success and r.calls == 0 and r.tree_size == 2


def test_nodes_stored_before_the_tolerance_is_known_are_tested_once_it_is():
    engine = ToyLangevinEngine(dt=0.005, kT=1.0)
    start, _ = _ends(engine)
    near = engine.create_handle(engine.get_coords(start) + 1e-4)       # roots far inside any measured tolerance
    r = rrt_connect(engine, _xy, start, near, x_fn=_xy, executor=SerialExecutor(), seed=0, max_calls=200_000,
                    tol_samples=6, connect_max_steps=0, **BOX)
    assert r.success and r.join_gap <= r.connect_tol
    assert r.tree_size <= 2 + 6                                           # joined as soon as the tolerance existed


def test_connect_continues_from_the_best_node_and_stops_at_the_first_failure():
    engine = ToyLangevinEngine(dt=0.005, kT=1.0)
    t = RRT(engine, _xy, executor=SerialExecutor(), seed=0, **BOX)
    root = t.add_node(engine.create_state((0.0, 0.0)), None)
    script = iter([(0.5, 0.0), (0.2, 0.0), (0.9, 0.0)]); seen = []

    def fake_extend(node, q):
        seen.append(node.id)
        return t.add_node(engine.create_state(next(script)), node.id)

    t.extend = fake_extend
    last, reached = t.connect(root, np.array([1.0, 0.0]), tol=0.01, max_steps=3, patience=2)
    assert seen == [0, 1, 1] and not reached                         # the step back (0.2) is not continued from
    assert np.allclose(last.cv, [0.9, 0.0])                           # and the best node is returned


def test_min_node_dist_keeps_the_tree_small():
    sizes = []
    for r_min in (0.0, 0.15):
        engine = ToyLangevinEngine(dt=0.005, kT=1.0)
        start, goal = _ends(engine)
        r = rrt_connect(engine, _xy, start, goal, x_fn=_xy, connect_tol=1e-9, min_node_dist=r_min,
                        executor=SerialExecutor(), seed=5, max_calls=5_000, **BOX)
        sizes.append(r.tree_size)
    assert sizes[1] < 0.7 * sizes[0]


def test_suggest_tau1_is_half_the_relaxation_time():
    engine = ToyLangevinEngine(dt=0.005, kT=1.0)
    start = engine.create_state(BASIN_A)
    out = R.suggest_tau1(engine, start, _xy, max_steps=400, n_traj=24, seed=0)
    assert 2 <= out["tau1"] <= 200 and out["tau1"] == max(1, out["relaxation_steps"] // 2)
    assert out["plateau"] > 0


def test_pair_distances_is_invariant_to_rotation_and_translation():
    rng = np.random.default_rng(0); x = rng.normal(size=(5, 3))
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    assert np.allclose(R.pair_distances(x), R.pair_distances(x @ q.T + 3.0))
    y = x.copy(); y[0, 0] += 0.3
    assert np.linalg.norm(R.pair_distances(x) - R.pair_distances(y)) > 0.01


# ---- target rules for high-dimensional descriptors (27 Nov 2026, late; PathGennie_QMMM/phaseX/TS2_rrt_pm6_f_nh2cl)
def _two_trees(**kw):
    engine = ToyLangevinEngine(dt=0.005, kT=1.0)
    a = RRT(engine, _xy, executor=SerialExecutor(), seed=0, **BOX, **kw); b = RRT(engine, _xy, executor=SerialExecutor(), seed=1, **BOX)
    a.other, b.other = b, a
    return engine, a, b


def test_partner_bias_takes_targets_from_the_other_tree():
    engine, a, b = _two_trees(partner_bias=1.0)
    a.add_node(engine.create_state((0.0, 0.0)), None)
    for p in ((1.0, 1.0), (1.5, -0.5), (0.3, 0.9)):
        b.add_node(engine.create_state(p), None)
    for _ in range(20):
        node, q = a.pick()
        assert node is a.nodes[0] and np.abs(b.cvs() - q).sum(axis=1).min() < 1e-12


def test_local_targets_start_from_sparse_regions_at_a_fixed_radius():
    engine, a, b = _two_trees(target_mode="local", local_radius=3.0)
    rng = np.random.default_rng(0)
    for p in 0.01 * rng.standard_normal((60, 2)):
        a.add_node(engine.create_state(p), None)                      # a dense cluster ...
    lone = a.add_node(engine.create_state((1.0, 1.0)), None)          # ... and one node far from it
    a.cv_steps = [0.05] * 10
    picks = [a.pick() for _ in range(200)]
    assert sum(n is lone for n, _ in picks) > 60                      # uniform choice would give about 3 of 200
    assert all(abs(np.linalg.norm(q - n.cv) - 0.15) < 1e-9 for n, q in picks)


def test_box_mode_is_unchanged_by_the_new_options():
    out = []
    for kw in ({}, dict(target_mode="box", partner_bias=0.0)):
        engine = ToyLangevinEngine(dt=0.005, kT=1.0)
        start, goal = _ends(engine)
        r = rrt_connect(engine, _xy, start, goal, x_fn=_xy, connect_tol=1e-9, executor=SerialExecutor(), seed=4, max_calls=1_500, **BOX, **kw)
        out.append(np.array([n.cv for n in r.trees[0]]))
    assert np.array_equal(out[0], out[1])


def test_rrt_connect_links_with_partner_and_local_targets():
    engine = ToyLangevinEngine(dt=0.005, kT=1.0)
    start, goal = _ends(engine)
    r = rrt_connect(engine, _xy, start, goal, x_fn=_xy, target_mode="local", partner_bias=0.5, executor=SerialExecutor(), seed=2, max_calls=300_000, **BOX)
    assert r.success


# ---- non-finite CV quarantine (spec: 541ea30, re-implemented on the reworked RRT) ---------------------------------
def _nan_rrt(cv_fn, n_expand=4, **kw):
    engine = ToyLangevinEngine(dt=0.005, kT=1.0)
    start = engine.create_state(BASIN_A)
    rrt = RRT(engine, cv_fn, tau1=4, tau2=2, n_expand=n_expand, executor=SerialExecutor(), seed=0, **BOX, **kw)
    return rrt, start, engine


def _flaky(bad_calls):
    state = {"n": 0}

    def cv(coords):
        state["n"] += 1
        return np.array([np.nan, np.nan]) if state["n"] in bad_calls else np.array([coords[0, 0], coords[0, 1]])
    return cv


def test_extend_quarantines_a_nonfinite_swarm_trial_and_counts_it():
    rrt, start, engine = _nan_rrt(_flaky({2}))          # call 1 = root, call 2 = first swarm trial
    result = rrt.build(start, max_iter=1, goal_tol=0.5)
    assert result.n_diverged == 1 and result.tree_size == 2
    assert all(np.isfinite(n.cv).all() for n in rrt.nodes)
    assert len(engine._cache) == 3                       # start, root clone, the new node: nothing leaked


def test_all_diverged_swarm_returns_none_counts_calls_and_the_search_continues():
    # calls 2-5 are the whole swarm of the first expansion; everything later is finite
    rrt, start, engine = _nan_rrt(_flaky({2, 3, 4, 5}))
    result = rrt.build(start, max_iter=3, goal_tol=0.5)
    assert result.n_diverged == 4
    assert result.tree_size == 3                         # root + the 2 later expansions
    assert result.calls == 4 * 4 + 2 * (4 * 4 + 2)       # the all-diverged swarm costs 4*tau1 but no tau2 runner
    assert len(engine._cache) == 4                       # start + root clone + 2 nodes: nothing leaked
    rrt2, start2, _ = _nan_rrt(_flaky(set(range(2, 6))))
    assert rrt2.extend(rrt2.add_node(rrt2.engine.clone_anchor(start2), None), np.zeros(2)) is None


def test_extend_raises_only_after_n_consecutive_all_diverged_expansions():
    state = {"bad": False}

    def cv(coords):
        return np.array([np.nan, np.nan]) if state["bad"] else _xy(coords)

    rrt, start, _ = _nan_rrt(cv, max_consecutive_diverged=3)
    root = rrt.add_node(rrt.engine.clone_anchor(start), None)
    state["bad"] = True
    assert rrt.extend(root, np.zeros(2)) is None and rrt.extend(root, np.zeros(2)) is None
    with pytest.raises(RuntimeError, match="consecutive"):
        rrt.extend(root, np.zeros(2))
    # a good expansion resets the streak; max_consecutive_diverged=None never raises
    state["bad"] = False
    rrt2, start2, _ = _nan_rrt(cv, max_consecutive_diverged=None)
    root2 = rrt2.add_node(rrt2.engine.clone_anchor(start2), None)
    state["bad"] = True
    assert all(rrt2.extend(root2, np.zeros(2)) is None for _ in range(30))


def test_diverged_runner_is_quarantined_and_not_stored():
    rrt, start, engine = _nan_rrt(_flaky({6}))           # call 6 = the tau2 runner
    result = rrt.build(start, max_iter=1, goal_tol=0.5)
    assert result.n_diverged == 1 and result.tree_size == 1
    assert len(engine._cache) == 2                       # start + root clone; the runner and swarm were released


def test_nonfinite_x_or_coordinates_never_reach_the_nearest_neighbour_arrays():
    state = {"n": 0}

    def x_fn(coords):
        state["n"] += 1
        return np.array([np.nan]) if state["n"] == 2 else np.array([coords[0, 0]])      # 2nd = first runner

    rrt, start, engine = _nan_rrt(_xy, x_fn=x_fn)
    rrt.build(start, max_iter=4, goal_tol=0.5)
    assert rrt.n_diverged == 1
    assert np.isfinite(rrt.cvs()).all() and np.isfinite(rrt.xs()).all()
    assert len(rrt.steps) == len(rrt.nodes) - 1 == len(rrt.cv_steps)    # no step recorded for the diverged one

    class NaNCoords(ToyLangevinEngine):
        poison = False

        def get_coords(self, handle):
            c = super().get_coords(handle)
            return c * np.nan if self.poison and handle > 3 else c

    eng = NaNCoords(dt=0.005, kT=1.0)
    rrt = RRT(eng, _xy, tau1=4, tau2=2, n_expand=1, executor=SerialExecutor(), seed=0, min_node_dist=0.01,
              max_consecutive_diverged=None, **BOX)
    root = rrt.add_node(eng.clone_anchor(eng.create_state(BASIN_A)), None)
    eng.poison = True
    for _ in range(4):
        assert rrt.extend(root, np.zeros(2)) is None
    assert len(rrt.nodes) == 1 and np.isfinite(rrt.cvs()).all() and np.isfinite(rrt.xs()).all()
    assert not np.isnan(rrt.dmin).any()


def test_engine_failure_releases_sibling_trial_handles():
    class Boom(ToyLangevinEngine):
        def run_segment(self, handle, n_steps, **kw):
            if kw.get("randomize_velocities") is False:
                raise OSError("engine died")
            return super().run_segment(handle, n_steps, **kw)

    eng = Boom(dt=0.005, kT=1.0)
    rrt = RRT(eng, _xy, tau1=4, tau2=2, n_expand=4, executor=SerialExecutor(), seed=0, **BOX)
    rrt.add_node(eng.clone_anchor(eng.create_state(BASIN_A)), None)
    with pytest.raises(OSError):
        rrt.extend(rrt.nodes[0], np.zeros(2))
    assert len(eng._cache) == 2                           # start + root only

    def bad_cv(coords):
        if bad_cv.armed:
            raise ValueError("cv failed")
        return _xy(coords)
    bad_cv.armed = False
    eng = ToyLangevinEngine(dt=0.005, kT=1.0)
    rrt = RRT(eng, bad_cv, tau1=4, tau2=2, n_expand=4, executor=SerialExecutor(), seed=0, **BOX)
    rrt.add_node(eng.clone_anchor(eng.create_state(BASIN_A)), None)
    bad_cv.armed = True
    with pytest.raises(ValueError):
        rrt.extend(rrt.nodes[0], np.zeros(2))
    assert len(eng._cache) == 2


def test_rrt_connect_survives_a_diverged_runner_and_reports_it():
    engine = ToyLangevinEngine(dt=0.005, kT=1.0)
    result = rrt_connect(
        engine, _flaky({7}), engine.create_state(BASIN_A), engine.create_state(BASIN_B), x_fn=None,
        lower=[-2.0, -2.0], upper=[2.0, 2.0], tau1=4, tau2=2, n_expand=4,
        executor=SerialExecutor(), seed=0, max_iter=3, connect_tol=0.01,
    )
    assert result.n_diverged == 1
    assert all(np.isfinite(n.cv).all() for t in result.trees for n in t)


def test_rrt_connect_with_an_all_diverged_swarm_stalls_and_still_stops_at_the_budget():
    engine = ToyLangevinEngine(dt=0.005, kT=1.0)
    result = rrt_connect(
        engine, _flaky(set(range(3, 11))), engine.create_state(BASIN_A), engine.create_state(BASIN_B), x_fn=_xy,
        lower=[-2.0, -2.0], upper=[2.0, 2.0], tau1=4, tau2=2, n_expand=4,
        executor=SerialExecutor(), seed=0, max_calls=100, connect_tol=0.01,
    )
    assert result.n_diverged >= 8 and not result.success and result.calls >= 100


def test_nonfinite_root_raises_value_error():
    rrt, start, _ = _nan_rrt(_flaky({1}))                # call 1 = the root measurement
    with pytest.raises(ValueError, match="non-finite"):
        rrt.add_node(rrt.engine.clone_anchor(start), None)
    assert len(rrt.engine._cache) == 1                   # only the caller's start; the root clone was released


def test_rrt_connect_nonfinite_goal_root_releases_the_start_root():
    engine = ToyLangevinEngine(dt=0.005, kT=1.0)
    start, goal = engine.create_state(BASIN_A), engine.create_state(BASIN_B)
    with pytest.raises(ValueError, match="non-finite"):
        rrt_connect(engine, _flaky({2}), start, goal, tau1=4, tau2=2, n_expand=4, executor=SerialExecutor(),
                    seed=0, max_calls=200, **BOX)
    assert len(engine._cache) == 2                       # start + goal only; neither root clone leaked
