"""OpenMMEngine.run_until and set_global_parameters on a 1-particle harmonic well (CPU)."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

openmm = pytest.importorskip("openmm")
from openmm import (  # noqa: E402
    CustomExternalForce, LangevinMiddleIntegrator, Platform, System, unit,
)
from openmm.app import Simulation, Topology  # noqa: E402

from pathgennie.backends.openmm.engine import OpenMMEngine  # noqa: E402


def _sim(k=10.0, seed=None, T=300.0):
    system = System()
    system.addParticle(12.0 * unit.amu)
    force = CustomExternalForce("0.5*k*(x*x + y*y + z*z)")
    force.addGlobalParameter("k", k)
    force.addParticle(0, [])
    system.addForce(force)
    top = Topology()
    top.addAtom("C", None, top.addResidue("X", top.addChain()))
    integ = LangevinMiddleIntegrator(T * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds)
    if seed is not None:
        integ.setRandomNumberSeed(seed)
    return Simulation(top, system, integ, Platform.getPlatformByName("CPU"))


def _engine(**kw):
    n_workers = kw.pop("n_workers", 1)
    seed = kw.pop("integ_seed", None)
    eng = OpenMMEngine(_sim(seed=seed), temperature=300.0, n_workers=n_workers, **kw)
    h = eng.create_state(np.zeros((1, 3)) * unit.nanometer)
    return eng, h


def test_run_until_stops_on_threshold():
    # Seeded integrator: with an unseeded one the walker can stay below the
    # threshold for all 5000 steps in a few % of runs (flaky in CI).
    eng, h0 = _engine(integ_seed=7)
    thr = 0.5  # Angstrom; thermal sigma = sqrt(kT/k) ~ 0.5 nm, so reached quickly
    stop = lambda c: c[0, 0] > thr  # noqa: E731
    h, steps, stopped, sub = eng.run_until(h0, 5000, stop, check_every=7, seed=3)
    assert stopped and sub is None
    assert steps % 7 == 0 and 0 < steps < 5000
    assert eng.get_coords(h)[0, 0] > thr
    # the stored state carries velocities
    assert eng._cache[h].getVelocities(asNumpy=True).shape == (1, 3)


def test_run_until_unreachable_runs_to_max_steps():
    eng, h0 = _engine()
    h, steps, stopped, sub = eng.run_until(h0, 53, lambda c: False, check_every=10, seed=1,
                                           save_subframes=True)
    assert not stopped and steps == 53
    assert sub.shape == (6, 1, 3)  # 5 full chunks + final partial chunk


def test_set_global_parameters_changes_energy():
    eng, h0 = _engine()
    eng.run_segment(h0, 20, randomize_velocities=True, seed=1)
    ctx = eng.sim.context
    pos = ctx.getState(getPositions=True).getPositions(asNumpy=True)
    assert abs(pos.value_in_unit(unit.nanometer)).max() > 0
    e0 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    assert e0 > 0
    eng.set_global_parameters(k=0.0)
    h, steps, _, _ = eng.run_until(h0, 20, lambda c: False, check_every=10, seed=2)
    e1 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    assert e1 == 0.0 and steps == 20
    eng.set_global_parameters(k=10.0)
    eng.run_segment(h, 5, randomize_velocities=False, seed=3)
    assert ctx.getParameter("k") == 10.0


@pytest.mark.parametrize("kw", [{"integ_seed": 0}, {"reproducible": True}])
def test_clones_with_different_seeds_diverge_on_pool(kw):
    eng, h0 = _engine(n_workers=2, **kw)
    a, b = eng.clone_anchor(h0), eng.clone_anchor(h0)
    with ThreadPoolExecutor(2) as ex:
        fa = ex.submit(eng.run_until, a, 200, lambda c: False, check_every=10, seed=11,
                       randomize_velocities=False)
        fb = ex.submit(eng.run_until, b, 200, lambda c: False, check_every=10, seed=12,
                       randomize_velocities=False)
        (ha, *_), (hb, *_) = fa.result(), fb.result()
    assert not np.allclose(eng.get_coords(ha), eng.get_coords(hb))
