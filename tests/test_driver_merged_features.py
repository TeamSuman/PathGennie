"""The qmmm-branch driver features (first-accept selection, trial log, selection memory, runner velocities) together
with the main-branch ones (serial scheme, cycle log, save_at, clean stop). Written for the merge of 14 Dec 2026."""

from __future__ import annotations

import csv
import json
import threading

import numpy as np
import pytest

from pathgennie.core.cyclelog import CycleLogger
from pathgennie.core.driver import PathGennieDriver
from pathgennie.core.memory import SelectionMemory
from pathgennie.core.parallel import SerialExecutor
from pathgennie.core.progress import EscapeMetric
from test_driver_first_accept import ScriptedEngine

X0 = lambda c: np.array([float(np.asarray(c).reshape(-1, 3)[0, 0])])  # noqa: E731


def _driver(engine, **kw):
    progress = EscapeMetric(X0, start_cv=np.array([0.0]), escape_metric="cv0")
    return PathGennieDriver(engine, progress, lambda c: False, executor=SerialExecutor(), seed=3, verbosity=0, **kw)


def test_serial_scheme_refuses_first_accept_and_memory():
    eng = ScriptedEngine(lambda seed, n: 0.1)
    with pytest.raises(ValueError, match="first_accept"):
        _driver(eng, scheme="serial", selection="first_accept")
    with pytest.raises(ValueError, match="memory"):
        _driver(eng, scheme="serial", memory=SelectionMemory(X0, cell=0.1, weight=0.1))


def test_first_accept_writes_both_logs_and_they_agree(tmp_path):
    """Cycle 0: an odd-seed sampler advances and is taken. The trial log and the cycle log tell the same story."""
    eng = ScriptedEngine(lambda seed, n: (0.1 if seed % 2 else -0.1) if n == 2 else 0.0)
    log = tmp_path / "trials.jsonl"
    d = _driver(eng, selection="first_accept", accept_batch=1, trial_log=str(log), cycle_logger=CycleLogger(tmp_path))
    d.run(eng.create_handle([0, 0, 0]), tau1=2, tau2=1, max_trial=6, max_cycle=4, save_freq=1)
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    cyc = list(csv.DictReader(open(tmp_path / "cycles.csv")))
    assert len(rows) == len(cyc) == 4
    for r, c in zip(rows, cyc):
        assert int(c["n_trials"]) == r["n_tried"]
        assert np.isclose(float(c["committed_metric"]), r["metric"])
        if not r["fallback"]:
            assert np.isclose(float(c["chosen_metric"]), r["sampler_metric"])
            assert r["trial_metrics"][r["chosen"]] > r["anchor_metric"]      # the taken sampler advanced


def test_fallback_cycle_is_logged_and_saved_with_save_at_end(tmp_path):
    """No sampler ever advances: every cycle is a tau1 + tau2 fallback, with frames on the block-end grid."""
    eng = ScriptedEngine(lambda seed, n: -0.1 if n == 2 else 0.05)           # samplers fall back; the fallback (n = 3) gains
    log = tmp_path / "trials.jsonl"
    d = _driver(eng, selection="first_accept", trial_log=str(log), cycle_logger=CycleLogger(tmp_path), save_at="end")
    traj, metrics = d.run(eng.create_handle([0, 0, 0]), tau1=2, tau2=1, max_trial=3, max_cycle=6, save_freq=3)
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert all(r["fallback"] and r["chosen"] is None and r["runner_metric"] is None for r in rows)
    np.testing.assert_allclose(metrics, 0.05 * np.arange(1, 7))
    np.testing.assert_allclose(traj[:, 0, 0], [0.15, 0.30])                  # cycles 2 and 5; the last is not repeated
    assert len(eng.state) == 2                                               # start handle and the anchor: nothing leaked


def test_fresh_runner_velocities_reach_the_runner_in_the_serial_scheme_too():
    eng = ScriptedEngine(lambda seed, n: 0.1)
    _driver(eng, scheme="serial", runner_velocities="fresh").run(
        eng.create_handle([0, 0, 0]), tau1=2, tau2=1, max_trial=4, max_cycle=2)
    assert [rand for n, _, rand in eng.calls if n == 1] == [True, True]


def test_clean_stop_writes_the_memory_side_file_and_resume_restores_exact_counts(tmp_path):
    """A stop request ends the run between checkpoints; the final checkpoint carries the memory counts."""
    pytest.importorskip("h5py")
    step = lambda seed, n: (0.012 if seed % 2 else 0.008) if n == 2 else 0.0   # noqa: E731
    run = dict(tau1=2, tau2=3, max_trial=4, save_freq=1, checkpoint_freq=4)

    eng = ScriptedEngine(step); ref = SelectionMemory(X0, cell=0.01, weight=0.1)
    _driver(eng, memory=ref, sigma=1e-3).run(eng.create_handle([0, 0, 0]), max_cycle=7, **run)

    ck = str(tmp_path / "ck.h5")
    eng = ScriptedEngine(step); mem = SelectionMemory(X0, cell=0.01, weight=0.1); stop = threading.Event()
    d = _driver(eng, memory=mem, sigma=1e-3, stop_event=stop)

    class StopAfter3:                                                        # sets the stop flag once cycle 2 is committed
        def log_trials(self, cycle, rows): pass
        def log_cycle(self, row, coords=None):
            if row["cycle"] == 2:
                stop.set()
        def close(self): pass

    d.cycle_logger = StopAfter3()
    d.run(eng.create_handle([0, 0, 0]), max_cycle=7, checkpoint_path=ck, **run)
    assert d.stopped_early and json.loads((tmp_path / "ck.h5.memory.json").read_text())["cycle"] == 2

    eng = ScriptedEngine(step); mem2 = SelectionMemory(X0, cell=0.01, weight=0.1)
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*selection memory.*")
        _driver(eng, memory=mem2, sigma=1e-3).run(eng.create_handle([0, 0, 0]), max_cycle=7, checkpoint_path=ck, **run)
    assert mem2.counts == ref.counts and mem2.total == ref.total
