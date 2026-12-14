"""Selection memory: a visit-count penalty in the softmax selection of the target-mode driver (phaseX/TS3, TS6).
The dynamics stay unbiased; only the choice among trials changes."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest

from pathgennie.core.driver import PathGennieDriver
from pathgennie.core.memory import SelectionMemory
from pathgennie.core.parallel import SerialExecutor
from pathgennie.core.progress import EscapeMetric
from test_driver_first_accept import ScriptedEngine

X0 = lambda c: np.array([float(np.asarray(c).reshape(-1, 3)[0, 0])])  # noqa: E731


def test_penalty_is_weight_times_log_one_plus_count_in_the_cell():
    m = SelectionMemory(X0, cell=0.1, weight=0.5)
    assert m.penalty([[0.12, 0, 0]]) == 0.0
    for x in (0.11, 0.15, 0.19, 0.21):              # three in cell 1, one in cell 2
        m.add([[x, 0, 0]])
    np.testing.assert_allclose(m.penalty([[0.13, 0, 0]]), 0.5 * np.log(4))
    np.testing.assert_allclose(m.penalty([[0.25, 0, 0]]), 0.5 * np.log(2))
    assert m.count([[0.05, 0, 0]]) == 0 and m.total == 4


def test_cells_can_differ_per_feature():
    f = lambda c: np.asarray(c, float).reshape(-1, 3)[0, :2]  # noqa: E731
    m = SelectionMemory(f, cell=[0.1, 10.0], weight=1.0)
    m.add([[0.05, 3.0, 0]])
    assert m.count([[0.09, 9.0, 0]]) == 1 and m.count([[0.11, 9.0, 0]]) == 0 and m.count([[0.05, 11.0, 0]]) == 0


def test_weight_and_cell_must_be_positive():
    with pytest.raises(ValueError):
        SelectionMemory(X0, cell=0.0, weight=1.0)
    with pytest.raises(ValueError):
        SelectionMemory(X0, cell=0.1, weight=-1.0)


def _engine():
    # samplers (tau1 = 2) go to x = 0.12 (odd seed) or 0.08 (even seed); the runner (tau2 = 3) stays put
    return ScriptedEngine(lambda seed, n: (0.12 if seed % 2 else 0.08) if n == 2 else 0.0)


def _driver(engine, memory=None, **kw):
    progress = EscapeMetric(X0, start_cv=np.array([0.0]), escape_metric="cv0")
    return PathGennieDriver(engine, progress, lambda c: False, executor=SerialExecutor(), seed=3, verbosity=0,
                            sigma=1e-3, memory=memory, **kw)


def test_memory_steers_the_choice_away_from_a_crowded_cell():
    eng = _engine()
    _driver(eng).run(eng.create_handle([0, 0, 0]), tau1=2, tau2=3, max_trial=8, max_cycle=1)
    seeds = [s for n, s, _ in eng.calls if n == 2]
    assert {s % 2 for s in seeds} == {0, 1}            # both kinds of sampler were drawn
    no_mem = max(h for h in eng.state)                 # last handle = committed runner
    assert eng.state[no_mem][0, 0] == pytest.approx(0.12)

    eng = _engine(); mem = SelectionMemory(X0, cell=0.1, weight=0.1)
    for _ in range(100):
        mem.add([[0.15, 0, 0]])                        # cell 1 holds 0.12, crowded; 0.08 is in empty cell 0
    _driver(eng, mem).run(eng.create_handle([0, 0, 0]), tau1=2, tau2=3, max_trial=8, max_cycle=1)
    assert eng.state[max(h for h in eng.state)][0, 0] == pytest.approx(0.08)


def test_memory_records_the_start_and_every_committed_anchor():
    eng = _engine(); mem = SelectionMemory(X0, cell=0.1, weight=0.0)
    _driver(eng, mem).run(eng.create_handle([0, 0, 0]), tau1=2, tau2=3, max_trial=4, max_cycle=3)
    assert mem.total == 4


def test_without_memory_the_driver_is_unchanged():
    a, b = _engine(), _engine()
    _driver(a).run(a.create_handle([0, 0, 0]), tau1=2, tau2=3, max_trial=8, max_cycle=4)
    _driver(b, SelectionMemory(X0, cell=0.1, weight=0.0)).run(b.create_handle([0, 0, 0]), tau1=2, tau2=3,
                                                                max_trial=8, max_cycle=4)
    assert a.calls == b.calls                          # weight 0: same seeds, same choices


def test_first_accept_with_memory_is_refused():
    with pytest.raises(ValueError):
        _driver(_engine(), SelectionMemory(X0, cell=0.1, weight=0.1), selection="first_accept")


def test_trial_log_carries_the_penalties(tmp_path):
    eng = _engine(); log = tmp_path / "t.jsonl"
    _driver(eng, SelectionMemory(X0, cell=0.1, weight=0.1), trial_log=str(log)).run(
        eng.create_handle([0, 0, 0]), tau1=2, tau2=3, max_trial=4, max_cycle=2)
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(rows[0]["penalties"]) == 4 and all(p >= 0 for p in rows[0]["penalties"])


def _resume_case(tmp_path, drop_side_file, **kw):
    ck = str(tmp_path / "ck.h5")
    run = dict(tau1=2, tau2=3, max_trial=4, save_freq=1, checkpoint_path=ck, checkpoint_freq=1)
    eng = _engine()
    _driver(eng, SelectionMemory(X0, cell=0.01, weight=0.1), **kw).run(eng.create_handle([0, 0, 0]), max_cycle=3, **run)
    if drop_side_file:
        (tmp_path / "ck.h5.memory.json").unlink()
    eng = _engine(); mem = SelectionMemory(X0, cell=0.01, weight=0.1)
    return mem, lambda: _driver(eng, mem, **kw).run(eng.create_handle([0, 0, 0]), max_cycle=5, **run)


def _uninterrupted(**kw):
    eng = _engine(); mem = SelectionMemory(X0, cell=0.01, weight=0.1)
    _driver(eng, mem, **kw).run(eng.create_handle([0, 0, 0]), tau1=2, tau2=3, max_trial=4, max_cycle=5, save_freq=1)
    return mem


@pytest.mark.parametrize("kw", [{}, {"save_subframes": True}])
def test_resume_restores_the_exact_counts(tmp_path, kw):
    """Review, 13 Dec 2026: a resumed run must see the counts of an uninterrupted one (start kept, no double count)."""
    pytest.importorskip("h5py")
    mem, resume = _resume_case(tmp_path, drop_side_file=False, **kw)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*selection memory.*")
        resume()
    ref = _uninterrupted(**kw)
    assert mem.counts == ref.counts and mem.total == ref.total


def test_resume_without_the_side_file_rebuilds_and_warns(tmp_path):
    pytest.importorskip("h5py")
    mem, resume = _resume_case(tmp_path, drop_side_file=True)
    with pytest.warns(RuntimeWarning, match="rebuilt from the"):
        resume()
    ref = _uninterrupted()
    assert mem.total == ref.total - 1                    # the start structure is not among the saved frames
    assert sum(mem.counts.values()) == mem.total


def test_bad_weight_cell_and_features_are_refused():
    with pytest.raises(ValueError):
        SelectionMemory(X0, cell=0.1, weight=float("nan"))
    with pytest.raises(ValueError):
        SelectionMemory(X0, cell=[0.1, 0.1], weight=0.1).add([[0.1, 0, 0]])
    with pytest.raises(ValueError):
        SelectionMemory(lambda c: np.array([np.nan]), cell=0.1, weight=0.1).add([[0.1, 0, 0]])


@pytest.mark.parametrize("damage", ["truncated", "stale"])
def test_resume_with_a_truncated_or_stale_side_file_rebuilds_and_warns(tmp_path, damage):
    pytest.importorskip("h5py")
    mem, resume = _resume_case(tmp_path, drop_side_file=False)
    side = tmp_path / "ck.h5.memory.json"
    if damage == "truncated":
        side.write_text(side.read_text()[:20])
    else:
        state = json.loads(side.read_text()); state["cycle"] -= 1; side.write_text(json.dumps(state))
    with pytest.warns(RuntimeWarning, match="rebuilt from the"):
        resume()
    assert not (tmp_path / "ck.h5.memory.json.tmp").exists()


def test_resume_with_another_cell_or_weight_is_refused(tmp_path):
    pytest.importorskip("h5py")
    _resume_case(tmp_path, drop_side_file=False)
    state = json.loads((tmp_path / "ck.h5.memory.json").read_text())
    assert state["cell"] == [0.01] and state["weight"] == 0.1
    with pytest.raises(ValueError, match="cell"):
        SelectionMemory(X0, cell=0.02, weight=0.1).load_state(state)
    with pytest.raises(ValueError, match="weight"):
        SelectionMemory(X0, cell=0.01, weight=0.2).load_state(state)
