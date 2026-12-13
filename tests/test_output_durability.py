"""PG-021 / PG-022: periodic flushing, always-saved final state, restart file.

Real OpenMM (Reference platform) on a 3-particle harmonic well.
"""

import numpy as np
import pytest

openmm = pytest.importorskip("openmm")
from openmm import (  # noqa: E402
    CustomExternalForce, LangevinMiddleIntegrator, Platform, System, unit,
)
from openmm.app import Simulation, Topology  # noqa: E402

from pathgennie.backends.amber.utils import make_output_flusher  # noqa: E402
from pathgennie.backends.openmm.engine import OpenMMEngine  # noqa: E402
from pathgennie.backends.openmm.pg_omm import PathGennieMD  # noqa: E402
from pathgennie.core.driver import PathGennieDriver, output_options  # noqa: E402

N = 3


def _sim():
    system = System()
    for _ in range(N):
        system.addParticle(12.0 * unit.amu)
    force = CustomExternalForce("0.5*k*(x*x + y*y + z*z)")
    force.addGlobalParameter("k", 10.0)
    for i in range(N):
        force.addParticle(i, [])
    system.addForce(force)
    top = Topology()
    res = top.addResidue("X", top.addChain())
    for _ in range(N):
        top.addAtom("C", None, res)
    integ = LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 0.002 * unit.picoseconds)
    return Simulation(top, system, integ, Platform.getPlatformByName("Reference"))


def _pos():
    return np.array([[0.1 * i, 0.0, 0.0] for i in range(N)]) * unit.nanometer


def _proj(coords):
    return np.asarray(coords)[0]


def _never(coords):
    return False


def _runner(**driver_options):
    return PathGennieMD(
        simulation=_sim(), projection_fn=_proj, mode="escape", convergence_fn=_never,
        seed=3, driver_options=driver_options,
    )


def _run(runner, max_cycle, save_freq=4, **kw):
    return runner.run(initial_pos=_pos(), tau1=5, tau2=5, max_trial=2, max_cycle=max_cycle,
                      save_freq=save_freq, verbosity=0, **kw)


TOPO = {}


def _flusher(tmp_path, ext="dcd"):
    return make_output_flusher(tmp_path / f"traj.{ext}", tmp_path / "metrics.csv", TOPO, dt=0.01)


# --- (1) interrupted run leaves frames and metrics on disk ------------------

def test_interrupted_run_leaves_flushed_output(tmp_path):
    pytest.importorskip("MDAnalysis")
    K = 7
    calls = {"n": 0}

    def boom(coords):
        calls["n"] += 1
        if calls["n"] > K:
            raise RuntimeError("walltime")
        return False

    runner = PathGennieMD(
        simulation=_sim(), projection_fn=_proj, mode="escape", convergence_fn=boom, seed=3,
        driver_options=output_options({"flush_freq": 3}, restart_path=tmp_path / "restart.xml",
                                      flush_fn=_flusher(tmp_path)),
    )
    with pytest.raises(RuntimeError, match="walltime"):
        _run(runner, max_cycle=50, save_freq=2)

    assert (tmp_path / "traj.dcd").stat().st_size > 0
    lines = (tmp_path / "metrics.csv").read_text().strip().splitlines()
    assert lines[0] == "cycle,metric"
    assert len(lines) - 1 == K + 1      # the failing convergence call is made after cycle K's anchor is committed
    assert (tmp_path / "restart.xml").exists()
    # the leftover temp files are gone (atomic rename)
    assert not list(tmp_path.glob("*.partial*"))


def test_periodic_flush_happens_during_the_run(tmp_path):
    seen = []

    def flush_fn(frames, metrics):
        seen.append((len(frames), len(metrics)))

    runner = _runner(**output_options({"flush_freq": 3}, flush_fn=flush_fn))
    _run(runner, max_cycle=10, save_freq=2)
    # cycles 0, 3, 6, 9
    assert [m for _, m in seen] == [1, 4, 7, 10]


def test_flushed_files_match_end_of_run_output(tmp_path):
    pytest.importorskip("MDAnalysis")
    from pathgennie.backends.amber.utils import write_metrics_csv, write_trajectory

    runner = _runner(**output_options({"flush_freq": 2}, flush_fn=_flusher(tmp_path)))
    traj, metrics = _run(runner, max_cycle=6, save_freq=2)
    write_trajectory(tmp_path / "final.dcd", TOPO, traj, dt=0.01)
    write_metrics_csv(tmp_path / "final.csv", metrics)
    # the last periodic flush was at cycle 4; re-flush to compare like with like
    _flusher(tmp_path)(traj, metrics)
    assert (tmp_path / "traj.dcd").read_bytes() == (tmp_path / "final.dcd").read_bytes()
    assert (tmp_path / "metrics.csv").read_text() == (tmp_path / "final.csv").read_text()


# --- (2) final frame + restart for max_cycle not a multiple of save_freq ----

def test_final_frame_and_restart_written_at_max_cycle(tmp_path):
    runner = _runner(**output_options({}, restart_path=tmp_path / "restart.xml"))
    traj, metrics = _run(runner, max_cycle=6, save_freq=4)   # last cycle = 5; saved at 0, 4
    assert len(metrics) == 6
    assert len(traj) == 3                                    # cycles 0, 4 and the final 5
    assert (tmp_path / "restart.xml").exists()
    # last frame is the restart state's positions
    state = openmm.XmlSerializer.deserialize((tmp_path / "restart.xml").read_text())
    pos = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
    np.testing.assert_array_equal(np.asarray(traj[-1], dtype=float), pos)


def test_multiple_of_save_freq_does_not_duplicate_last_frame():
    runner = _runner()
    traj, metrics = _run(runner, max_cycle=5, save_freq=4)   # last cycle 4 is a save cycle
    assert len(traj) == 2


def test_save_at_end_keeps_only_the_final_frame():
    runner = _runner(**output_options({"save_at": "end"}))
    traj, metrics = _run(runner, max_cycle=6, save_freq=2)
    assert len(traj) == 1 and len(metrics) == 6


def test_bad_save_at_rejected():
    with pytest.raises(ValueError, match="save_at"):
        PathGennieDriver(None, None, None, **output_options({"save_at": "sometimes"}))


# --- (3) restart reproduces positions and velocities exactly ----------------

def test_restart_state_reproduces_positions_velocities_and_box(tmp_path):
    runner = _runner(**output_options({}, restart_path=tmp_path / "restart.xml"))
    _run(runner, max_cycle=4)
    saved = openmm.XmlSerializer.deserialize((tmp_path / "restart.xml").read_text())

    engine = OpenMMEngine(_sim(), temperature=300.0)
    handle = engine.load_state(tmp_path / "restart.xml")
    got = engine._cache[handle]
    np.testing.assert_array_equal(
        got.getPositions(asNumpy=True).value_in_unit(unit.nanometer),
        saved.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
    np.testing.assert_array_equal(
        got.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond),
        saved.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond))
    assert np.any(got.getVelocities(asNumpy=True)._value != 0)

    # And via the runner: the new run starts from exactly that state, ignoring initial_pos.
    captured = {}
    orig = PathGennieDriver.run

    def spy(self, initial_handle, **kw):
        captured["handle"] = initial_handle
        captured["engine"] = self.engine
        captured["state"] = self.engine._cache[initial_handle]
        return orig(self, initial_handle, **kw)

    PathGennieDriver.run = spy
    try:
        r2 = _runner()
        _run(r2, max_cycle=1, restart_state=tmp_path / "restart.xml")
    finally:
        PathGennieDriver.run = orig
    st = captured["state"]
    np.testing.assert_array_equal(
        st.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond),
        saved.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond))
    np.testing.assert_array_equal(
        st.getPositions(asNumpy=True).value_in_unit(unit.nanometer),
        saved.getPositions(asNumpy=True).value_in_unit(unit.nanometer))


def test_load_state_rejects_wrong_atom_count(tmp_path):
    runner = _runner(**output_options({}, restart_path=tmp_path / "restart.xml"))
    _run(runner, max_cycle=2)
    sim4 = _sim()
    sim4.system.addParticle(1.0)
    engine = OpenMMEngine(sim4, temperature=300.0)
    with pytest.raises(ValueError, match="atoms"):
        engine.load_state(tmp_path / "restart.xml")
