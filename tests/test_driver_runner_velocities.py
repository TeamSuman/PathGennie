"""runner_velocities: the tau2 runner either continues the chosen sampler's velocities (default, the PathGennie rule)
or starts from fresh Maxwell-Boltzmann velocities at the sampler's end coordinates (phaseX/TS8, 29 Nov 2026)."""

from __future__ import annotations

import numpy as np
import pytest

from pathgennie.core.driver import PathGennieDriver
from pathgennie.core.parallel import SerialExecutor
from pathgennie.core.progress import EscapeMetric
from test_driver_first_accept import ScriptedEngine

X0 = lambda c: np.array([float(np.asarray(c).reshape(-1, 3)[0, 0])])  # noqa: E731


def _run(**kw):
    eng = ScriptedEngine(lambda seed, n: 0.1 if n == 2 else 0.0)   # samplers tau1 = 2, runner tau2 = 1
    progress = EscapeMetric(X0, start_cv=np.array([0.0]), escape_metric="cv0")
    PathGennieDriver(eng, progress, lambda c: False, executor=SerialExecutor(), seed=3, verbosity=0, **kw).run(
        eng.create_handle([0, 0, 0]), tau1=2, tau2=1, max_trial=4, max_cycle=3)
    return eng


def test_default_runner_continues_the_sampler_velocities():
    runners = [r for n, _, r in _run().calls if n == 1]
    assert len(runners) == 3 and not any(runners)


def test_fresh_runner_redraws_velocities():
    runners = [r for n, _, r in _run(runner_velocities="fresh").calls if n == 1]
    assert len(runners) == 3 and all(runners)


def test_fresh_runner_leaves_the_samplers_and_the_seed_stream_unchanged():
    a, b = _run(), _run(runner_velocities="fresh")
    assert [(n, s) for n, s, _ in a.calls] == [(n, s) for n, s, _ in b.calls]
    assert all(r for n, _, r in b.calls if n == 2)


def test_unknown_runner_velocities_is_an_error():
    with pytest.raises(ValueError):
        _run(runner_velocities="hot")


def test_subframe_replay_follows_the_runner_velocity_rule():
    """The replay that regenerates subframes must run the runner as the committed segment did (review, 13 Dec 2026)."""
    for mode, fresh in (("continue", False), ("fresh", True)):
        runners = [r for n, _, r in _run(runner_velocities=mode, save_subframes=True).calls if n == 1]
        assert len(runners) > 3                      # committed runners plus their replays
        assert all(r == fresh for r in runners)
