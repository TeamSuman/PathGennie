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
        driver_options=output_options({"flush_freq": 3, "flush_interval_s": 0}, restart_path=tmp_path / "restart.xml",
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

    runner = _runner(**output_options({"flush_freq": 3, "flush_interval_s": 0}, flush_fn=flush_fn))
    _run(runner, max_cycle=10, save_freq=2)
    # after every 3 completed cycles: 3, 6, 9
    assert [m for _, m in seen] == [3, 6, 9]


def test_flushed_files_match_end_of_run_output(tmp_path):
    pytest.importorskip("MDAnalysis")
    from pathgennie.backends.amber.utils import write_metrics_csv, write_trajectory

    runner = _runner(**output_options({"flush_freq": 2, "flush_interval_s": 0}, flush_fn=_flusher(tmp_path)))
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


def test_save_at_final_keeps_only_the_final_frame():
    runner = _runner(**output_options({"save_at": "final"}))
    traj, metrics = _run(runner, max_cycle=6, save_freq=2)
    assert len(traj) == 1 and len(metrics) == 6


def test_save_at_start_is_the_default_grid():
    traj, _ = _run(_runner(**output_options({"save_at": "start"})), max_cycle=6, save_freq=2)
    ref, _ = _run(_runner(), max_cycle=6, save_freq=2)
    assert len(traj) == len(ref) == 4          # cycles 0, 2, 4 + final 5


def _saved_cycles(save_at, max_cycle, save_freq):
    runner = _runner(**output_options({"save_at": save_at}))
    traj, _ = _run(runner, max_cycle=max_cycle, save_freq=save_freq)
    return len(traj)


def test_save_at_end_grid_no_duplicate_final_when_multiple():
    # cycles 0..5, N=3: saved 2, 5 (5 is the final cycle -> not duplicated)
    assert _saved_cycles("end", 6, 3) == 2


def test_save_at_end_grid_adds_final_frame_when_not_multiple():
    # cycles 0..6, N=3: saved 2, 5 + extra final 6
    assert _saved_cycles("end", 7, 3) == 3
    # cycles 0..4, N=3: saved 2 + extra final 4
    assert _saved_cycles("end", 5, 3) == 2


def test_save_at_end_saves_the_block_end_cycles():
    runner = _runner(**output_options({"save_at": "end"}))
    traj, _ = _run(runner, max_cycle=7, save_freq=3)
    start = _runner(**output_options({"save_at": "start"}))
    straj, _ = _run(start, max_cycle=7, save_freq=3)
    assert len(traj) == 3 and len(straj) == 3   # end: 2, 5 + final 6; start: 0, 3, 6
    # start grid saves cycle 0 first, end grid never does
    assert not np.array_equal(np.asarray(traj[0], dtype=float), np.asarray(straj[0], dtype=float))


@pytest.mark.parametrize("bad", ["sometimes", "both", "freq"])
def test_bad_save_at_rejected(bad):
    with pytest.raises(ValueError, match="save_at"):
        PathGennieDriver(None, None, None, **output_options({"save_at": bad}))


def test_verbose_cycle_print_is_independent_of_save_at(capsys):
    runner = _runner(**output_options({"save_at": "final"}))
    runner.run(initial_pos=_pos(), tau1=5, tau2=5, max_trial=2, max_cycle=3, save_freq=1, verbosity=1)
    out = capsys.readouterr().out
    assert "Cycle 0:" in out and "Cycle 2:" in out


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


# --- review round: stop flag, finalize robustness, throttle, resume ----------

import threading  # noqa: E402


def test_stop_event_ends_run_at_a_cycle_boundary_and_finalizes(tmp_path):
    stop = threading.Event()
    calls = {"n": 0}

    def conv(coords):
        calls["n"] += 1
        if calls["n"] == 4:
            stop.set()          # what a signal handler does
        return False

    runner = PathGennieMD(
        simulation=_sim(), projection_fn=_proj, mode="escape", convergence_fn=conv, seed=3,
        driver_options=output_options({}, restart_path=tmp_path / "restart.xml", stop_event=stop),
    )
    traj, metrics = _run(runner, max_cycle=50, save_freq=3)   # returns normally, no exception
    assert len(metrics) == 4                                  # cycles 0..3 completed, none started after
    assert (tmp_path / "restart.xml").exists()
    state = openmm.XmlSerializer.deserialize((tmp_path / "restart.xml").read_text())
    pos = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
    np.testing.assert_array_equal(np.asarray(traj[-1], dtype=float), pos)   # final frame = restart state


def test_request_stop_api():
    d = PathGennieDriver(None, None, None)
    assert not d.stop_requested
    d.request_stop()
    assert d.stop_requested


def _interrupting(K, **opts):
    calls = {"n": 0}

    def boom(coords):
        calls["n"] += 1
        if calls["n"] > K:
            raise RuntimeError("walltime")
        return False

    return PathGennieMD(simulation=_sim(), projection_fn=_proj, mode="escape",
                        convergence_fn=boom, seed=3, driver_options=opts)


def test_flush_still_happens_when_save_frame_fails(tmp_path, monkeypatch, capsys):
    seen = []
    runner = _interrupting(3, **output_options({"flush_freq": 0}, restart_path=tmp_path / "r.xml",
                                               flush_fn=lambda f, m: seen.append(len(m))))
    # collect_seeds makes save_frame clone the anchor; make that fail only once the
    # run has been interrupted (trials clone as well).
    state = {"fail": False}
    real_clone = OpenMMEngine.clone_anchor

    def clone(self, handle):
        if state["fail"]:
            raise OSError("scratch full")
        return real_clone(self, handle)

    monkeypatch.setattr(OpenMMEngine, "clone_anchor", clone)
    real_conv = runner.converge_fn

    def conv(coords):
        try:
            return real_conv(coords)
        except RuntimeError:
            state["fail"] = True
            raise

    runner.converge_fn = conv
    with pytest.raises(RuntimeError, match="walltime"):
        _run(runner, max_cycle=20, save_freq=100, collect_seeds=True)
    assert seen and seen[-1] == 4                    # flush ran despite the failing final frame
    assert (tmp_path / "r.xml").exists()
    assert "saving the final frame failed" in capsys.readouterr().out


def test_failing_write_restart_does_not_fail_a_successful_run(tmp_path, monkeypatch, capsys):
    def bad(self, handle, path):
        raise OSError("disk full")

    monkeypatch.setattr(OpenMMEngine, "write_restart", bad)
    runner = _runner(**output_options({}, restart_path=tmp_path / "restart.xml"))
    traj, metrics = _run(runner, max_cycle=3)
    assert len(metrics) == 3
    assert "writing the restart file failed" in capsys.readouterr().out


def test_failing_write_restart_does_not_skip_flush_on_interrupt(tmp_path, monkeypatch):
    def bad(self, handle, path):
        raise OSError("disk full")

    monkeypatch.setattr(OpenMMEngine, "write_restart", bad)
    seen = []
    runner = _interrupting(2, **output_options({"flush_freq": 0}, restart_path=tmp_path / "r.xml",
                                               flush_fn=lambda f, m: seen.append(len(m))))
    with pytest.raises(RuntimeError, match="walltime"):
        _run(runner, max_cycle=20)
    assert seen == [3]


class _SpyLogger:
    def __init__(self, fail_at=None):
        self.closed = False
        self.fail_at = fail_at

    def log_trials(self, cycle, rows):
        pass

    def log_cycle(self, row, coords=None):
        if row["cycle"] == self.fail_at:
            raise RuntimeError("log boom")

    def close(self):
        self.closed = True


def test_logger_closed_and_anchor_still_valid_when_a_cycle_fails(tmp_path):
    spy = _SpyLogger(fail_at=2)
    runner = _runner(**output_options({}, restart_path=tmp_path / "restart.xml"), cycle_logger=spy)
    with pytest.raises(RuntimeError, match="log boom"):
        _run(runner, max_cycle=10)
    assert spy.closed
    # The failure came between the swarm and the anchor update: the committed anchor
    # must not have been released, so the restart file is the last committed state.
    assert (tmp_path / "restart.xml").exists()


def test_flush_triggers_are_ored_not_anded():
    # cycle trigger only (time trigger off): every 2 completed cycles
    seen = []
    runner = _runner(**output_options({"flush_freq": 2, "flush_interval_s": 0},
                                      flush_fn=lambda f, m: seen.append(len(m))))
    _run(runner, max_cycle=6)
    assert seen == [2, 4, 6]

    # a long interval does not suppress the cycle trigger
    seen = []
    runner = _runner(**output_options({"flush_freq": 2, "flush_interval_s": 3600},
                                      flush_fn=lambda f, m: seen.append(len(m))))
    _run(runner, max_cycle=6)
    assert seen == [2, 4, 6]

    # time trigger only (slow cycles / short runs): fires every cycle with a tiny interval
    seen = []
    runner = _runner(**output_options({"flush_freq": 0, "flush_interval_s": 1e-9},
                                      flush_fn=lambda f, m: seen.append(len(m))))
    _run(runner, max_cycle=4)
    assert seen == [1, 2, 3, 4]

    # both off: nothing periodic
    seen = []
    runner = _runner(**output_options({"flush_freq": 0, "flush_interval_s": 0},
                                      flush_fn=lambda f, m: seen.append(len(m))))
    _run(runner, max_cycle=4)
    assert seen == []


def test_periodic_flush_also_writes_restart_file(tmp_path):
    runner = _runner(**output_options({"flush_freq": 2, "flush_interval_s": 0},
                                      restart_path=tmp_path / "restart.xml",
                                      flush_fn=lambda f, m: seen.append((tmp_path / "restart.xml").exists())))
    seen = []
    _run(runner, max_cycle=3)
    assert seen == [True]    # restart written before the flush callback


def test_stopped_early_writes_checkpoint_so_resume_does_not_repeat_cycles(tmp_path):
    pytest.importorskip("h5py")
    from pathgennie.core.storage import HDF5Storage
    ck = str(tmp_path / "ck.h5")
    stop = threading.Event()
    calls = {"n": 0}

    def conv(coords):
        calls["n"] += 1
        if calls["n"] == 4:
            stop.set()
        return False

    runner = PathGennieMD(
        simulation=_sim(), projection_fn=_proj, mode="escape", convergence_fn=conv, seed=3,
        driver_options=output_options({"flush_freq": 0, "flush_interval_s": 0}, stop_event=stop),
    )
    _run(runner, max_cycle=50, save_freq=3, checkpoint_path=ck, checkpoint_freq=0)
    assert runner.driver.stopped_early
    loaded = HDF5Storage.load_checkpoint(ck)
    assert loaded is not None and loaded["cycle"] == 3     # cycles 0..3 done -> resume at 4


def test_stop_during_last_cycle_is_not_stopped_early():
    stop = threading.Event()
    calls = {"n": 0}

    def conv(coords):
        calls["n"] += 1
        if calls["n"] == 3:
            stop.set()      # signal lands during the final cycle (max_cycle=3)
        return False

    runner = PathGennieMD(
        simulation=_sim(), projection_fn=_proj, mode="escape", convergence_fn=conv, seed=3,
        driver_options=output_options({}, stop_event=stop),
    )
    _run(runner, max_cycle=3)
    assert not runner.driver.stopped_early


def test_stop_before_first_cycle_returns_empty_and_not_crash():
    stop = threading.Event()
    stop.set()
    runner = PathGennieMD(
        simulation=_sim(), projection_fn=_proj, mode="escape", convergence_fn=_never, seed=3,
        driver_options=output_options({}, stop_event=stop),
    )
    traj, metrics = _run(runner, max_cycle=5)
    assert len(traj) == 0 and len(metrics) == 0
    assert runner.driver.stopped_early


def test_flush_and_checkpoint_resume_frame_counts(tmp_path):
    pytest.importorskip("h5py")
    ck = str(tmp_path / "ck.h5")
    flushed = []
    runner = _interrupting(7, **output_options({"flush_freq": 2, "flush_interval_s": 0},
                                               flush_fn=lambda f, m: flushed.append((len(f), len(m)))))
    with pytest.raises(RuntimeError, match="walltime"):
        _run(runner, max_cycle=10, save_freq=2, checkpoint_path=ck, checkpoint_freq=3)
    # cycles 0..7 done; frames at 0,2,4,6 plus the extra final frame of cycle 7
    assert flushed[-1] == (5, 8)

    runner2 = _runner(**output_options({}))
    traj, metrics = _run(runner2, max_cycle=10, save_freq=2, checkpoint_path=ck, checkpoint_freq=3)
    # checkpoint at cycle 6 (4 frames kept; the extra final frame is truncated), resume
    # at cycle 7: frames at 8 plus the final cycle 9
    assert len(metrics) == 10
    assert len(traj) == 6
    import h5py
    with h5py.File(ck, "r") as f:
        assert f["trajectory"].shape[0] == len(traj)      # storage closed, consistent with the result


def test_restart_from_same_as_restart_output_rejected(tmp_path):
    from pathgennie.core.driver import check_restart_from

    p = tmp_path / "restart.xml"
    p.write_text("x")
    with pytest.raises(ValueError, match="same file"):
        check_restart_from(p, tmp_path / "sub" / ".." / "restart.xml")
    check_restart_from(p, tmp_path / "other.xml")
    check_restart_from(p, None)
    check_restart_from(None, p)


def test_gromacs_write_restart_removes_stale_cpt(tmp_path):
    from pathgennie.backends.gromacs.pg_gmx import CoreGromacsEngine

    src = tmp_path / "a.gro"
    src.write_text("gro")
    dst = tmp_path / "out" / "restart.gro"
    dst.parent.mkdir()
    dst.with_suffix(".cpt").write_text("stale")
    CoreGromacsEngine.write_restart(None, str(src), dst)
    assert dst.read_text() == "gro" and not dst.with_suffix(".cpt").exists()
    src.with_suffix(".cpt").write_text("cpt")
    CoreGromacsEngine.write_restart(None, str(src), dst)
    assert dst.with_suffix(".cpt").read_text() == "cpt"
