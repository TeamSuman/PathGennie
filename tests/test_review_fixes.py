"""Seeding, atomic final writes, stop-signal reentrancy and refiner truncation fixes."""

import os
import signal
import threading
from pathlib import Path

import numpy as np
import pytest

openmm = pytest.importorskip("openmm")
from openmm import CustomExternalForce, System, unit  # noqa: E402
from openmm.app import Topology  # noqa: E402

from pathgennie.backends.openmm import engine as eng_mod  # noqa: E402
from pathgennie.backends.openmm.engine import OpenMMEngine, derive_context_seed  # noqa: E402


def _system_and_topology():
    system = System()
    topology = Topology()
    residue = topology.addResidue("X", topology.addChain())
    force = CustomExternalForce("0.5*k*(x*x + y*y + z*z)")
    force.addGlobalParameter("k", 10.0)
    for i in range(3):
        system.addParticle(12.0 * unit.amu)
        topology.addAtom("C", None, residue)
        force.addParticle(i, [])
    system.addForce(force)
    return system, topology


# --- F1: the CLI path seeds the primary integrator ---------------------------

@pytest.fixture
def fake_amber(monkeypatch):
    import pathgennie.backends.openmm.pg_openmm as pgo

    class FakeTop:
        def __init__(self, path):
            self.system, self.topology = _system_and_topology()

        def createSystem(self, **kw):
            return self.system

    class FakeCrd:
        def __init__(self, path):
            self.positions = unit.Quantity(np.zeros((3, 3)) + 0.1, unit.nanometer)
            self.boxVectors = None

    monkeypatch.setattr(pgo, "AmberPrmtopFile", FakeTop)
    monkeypatch.setattr(pgo, "AmberInpcrdFile", FakeCrd)
    return pgo


def _final_positions(pgo, seed):
    # CPU, not Reference: in OpenMM 8.2 the Reference platform's Langevin random
    # stream is process-global, so this check failed depending on test order.
    sim = pgo.build_simulation(
        Path("x.prmtop"), Path("x.inpcrd"), temperature=300.0, timestep_ps=0.002,
        friction_per_ps=1.0, platform_name="CPU", seed=seed)
    sim.context.setVelocitiesToTemperature(300.0, 5)
    sim.step(20)
    return sim.context.getState(getPositions=True).getPositions(asNumpy=True)._value


def test_build_simulation_seed_makes_langevin_runs_identical(fake_amber):
    a, b = _final_positions(fake_amber, 11), _final_positions(fake_amber, 11)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, _final_positions(fake_amber, 12))


# --- F2: seed derivation ------------------------------------------------------

def test_derive_context_seed_decorrelates_consecutive_seeds():
    assert derive_context_seed(5, 1) == derive_context_seed(5, 1)
    assert derive_context_seed(5, 1) != derive_context_seed(6, 0)   # seed+index collision case
    vals = {derive_context_seed(s, i) for s in range(20) for i in range(5)}
    assert len(vals) == 100 and all(0 < v < 2**31 - 1 for v in vals)


def test_reproducible_without_seed_leaves_clones_random():
    from test_openmm_engine import _build_reference_simulation  # noqa: PLC0415
    e = OpenMMEngine(_build_reference_simulation("langevin"), temperature=300.0,
                     n_workers=3, reproducible=True)
    assert [c.getIntegrator().getRandomNumberSeed() for c in e._contexts[1:]] == [0, 0]


def test_clone_seeds_use_derived_seeds():
    from test_openmm_engine import _build_reference_simulation  # noqa: PLC0415
    e = OpenMMEngine(_build_reference_simulation("langevin"), temperature=300.0,
                     n_workers=3, reproducible=True, seed=11)
    got = [c.getIntegrator().getRandomNumberSeed() for c in e._contexts[1:]]
    assert got == [derive_context_seed(11, 1), derive_context_seed(11, 2)]


# --- F3: atomic final writes ---------------------------------------------------

def test_atomic_write_keeps_old_file_when_writer_fails(tmp_path):
    from pathgennie.backends.amber.utils import atomic_write
    target = tmp_path / "metrics.csv"
    atomic_write(target, lambda t: t.write_text("good\n"))
    assert target.read_text() == "good\n"

    def boom(t):
        t.write_text("par")
        raise RuntimeError("killed mid-write")

    with pytest.raises(RuntimeError):
        atomic_write(target, boom)
    assert target.read_text() == "good\n"


# --- F4: handler is not reentrant ---------------------------------------------

@pytest.mark.skipif(not hasattr(signal, "SIGUSR1"), reason="POSIX signals")
def test_repeated_signal_does_not_call_event_set_again():
    from pathgennie.core.stopsignal import StopSignal, stop_on_signal
    old = signal.getsignal(signal.SIGUSR1)
    state = StopSignal()
    calls = []
    real_set = state.event.set
    state.event.set = lambda: (calls.append(1), real_set())[1]
    try:
        with stop_on_signal("USR1", state):
            os.kill(os.getpid(), signal.SIGUSR1)
            os.kill(os.getpid(), signal.SIGUSR1)
    finally:
        signal.signal(signal.SIGUSR1, old)
    assert len(calls) == 1


# --- F7 / F8 / F9: refinement -------------------------------------------------

def test_refinement_metadata_has_resolved_backend_and_truncated_count(tmp_path):
    from test_refiner_budget import CYCLE, _cfg, _path, _seeded_walkers  # noqa: F401
    from pathrefinement.refiner import PathRefiner
    path, mb = _path()
    res = PathRefiner(mb, _cfg(n_iterations=1)).refine(path)
    assert res.metadata["nn_backend_resolved"] == "numpy"
    assert res.n_walkers_truncated == 0
    res.save(str(tmp_path))
    import json
    assert json.loads((tmp_path / "metadata.json").read_text())["n_walkers_truncated"] == 0


def test_walkers_truncated_by_cap_are_dropped_and_counted(monkeypatch):
    import pathrefinement.refiner as rmod
    from test_refiner_budget import CYCLE, _cfg, _path
    path, mb = _path()
    traj = np.linspace(path[0], path[-1], 5)
    seq = iter([rmod._walker_result(traj, CYCLE, False, True),
                rmod._walker_result(traj, CYCLE, False, False)])
    monkeypatch.setattr(rmod, "_run_walker", lambda a: next(seq))
    ref = rmod.PathRefiner(mb, _cfg(n_trajectories=2, max_walker_evals=10 * CYCLE))
    cv = rmod.PathCV(path[:, None, :], enforce_equidistance=False, normalize_output=True)
    out = ref._collect_trajectories(cv, path[0], 0)
    assert len(out) == 1 and ref.n_truncated == 1


def test_pool_is_terminated_on_exception(monkeypatch):
    import pathrefinement.refiner as rmod
    from test_refiner_budget import _cfg, _path
    events = []

    class Pool:
        def __init__(self, processes=None):
            pass

        def map(self, fn, args):
            raise KeyboardInterrupt

        def close(self):
            events.append("close")

        def terminate(self):
            events.append("terminate")

        def join(self):
            events.append("join")

    class Ctx:
        pass
    Ctx.Pool = Pool
    monkeypatch.setattr(rmod.multiprocessing, "get_context", lambda *_: Ctx)
    path, mb = _path()
    ref = rmod.PathRefiner(mb, _cfg(n_workers=2))
    cv = rmod.PathCV(path[:, None, :], enforce_equidistance=False, normalize_output=True)
    with pytest.raises(KeyboardInterrupt):
        ref._collect_trajectories(cv, path[0], 0)
    assert events == ["terminate", "join"]


def _truncating_run(**cfg_kw):
    from test_refiner_budget import CYCLE, _cfg, _path
    import pathrefinement.refiner as rmod
    path, mb = _path()
    return CYCLE, rmod.PathRefiner(mb, _cfg(**cfg_kw)).refine(path)


def test_walker_cap_truncation_is_not_a_budget_hit(capsys):
    from test_refiner_budget import CYCLE
    cyc, res = _truncating_run(max_walker_evals=2 * CYCLE, max_total_evals=10**9)
    assert not res.budget_hit
    assert res.n_walkers_truncated > 0
    assert res.n_iterations_run == 0 and len(res.path_history) == 1
    assert "max_walker_evals" in capsys.readouterr().out


def test_all_truncated_without_total_does_not_count_an_iteration(capsys):
    from test_refiner_budget import CYCLE
    cyc, res = _truncating_run(max_walker_evals=2 * CYCLE, n_iterations=3)
    assert not res.budget_hit
    assert res.n_iterations_run == 0
    assert res.n_iterations_run == len(res.path_history) - 1
    assert "truncated" in capsys.readouterr().out


def test_all_truncated_by_budget_share_is_a_budget_hit(capsys):
    from test_refiner_budget import CYCLE
    # Share per walker (2 cycles) is below what a walker needs to finish.
    cyc, res = _truncating_run(max_total_evals=6 * CYCLE)
    assert res.n_iterations_run == 0 and len(res.path_history) == 1
    assert res.n_walkers_truncated > 0 and res.budget_hit
    assert "budget share" in capsys.readouterr().out


def test_unfundable_first_wave_does_not_count_an_iteration():
    # Budget covers one cycle but not one per walker: no walker starts, no path is
    # appended, and the iteration must not be counted.
    from test_refiner_budget import CYCLE, _cfg, _path
    from pathrefinement.refiner import PathRefiner
    path, mb = _path()
    res = PathRefiner(mb, _cfg(n_trajectories=3, max_total_evals=2 * CYCLE)).refine(path)
    assert res.budget_hit
    assert res.n_iterations_run == len(res.path_history) - 1
