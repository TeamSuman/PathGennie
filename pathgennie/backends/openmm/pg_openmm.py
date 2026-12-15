#!/usr/bin/env python
"""Generic PathGennie OpenMM runner driven by a case-local input.yaml."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
# --- optional-backend guard -------------------------------------------------
# OpenMM is an optional extra as of this release: it is a large conda-forge
# package and AMBER/GROMACS-only users were forced to install it. This check runs
# BEFORE the real openmm imports below so the failure names the install command
# instead of surfacing a bare "No module named 'openmm'". The CLI dispatches this
# module lazily, so only `pathgennie openmm` is affected.
try:
    import openmm as _openmm_check  # noqa: F401
except ImportError as _exc:  # pragma: no cover - exercised via the guard test
    raise ImportError(
        "The OpenMM backend requires the 'openmm' package, which is no longer a "
        "core PathGennie dependency.\n"
        "Install it with:  pip install 'pathgennie[openmm]'\n"
        "             or:  conda install -c conda-forge openmm\n"
        f"Underlying import error: {_exc}"
    ) from _exc
# ---------------------------------------------------------------------------
from openmm import LangevinMiddleIntegrator, Platform, unit
from openmm.app import PME, AmberInpcrdFile, AmberPrmtopFile, HBonds, Simulation

from pathgennie.core.cyclelog import build_cycle_logger
from pathgennie.core.stopsignal import run_with_stop_signal, stop_on_signal
from pathgennie.core.driver import check_restart_from, output_options, scheme_options, selection_options
from pathgennie.core.box import FrameCoords, call_with_box
from pathgennie.backends.amber.utils import (
    enrich_args,
    load_function,
    parse_prmtop,
    read_rst7_box,
    read_rst7_coords,
    resolve_case_path,
    atomic_write,
    make_output_flusher,
    wrap_frames_pbc,
    write_metrics_csv,
    write_trajectory,
)
from pathgennie.backends.gromacs.utils import (
    read_gro_box,
    read_gro_coords,
    read_masses_from_topology,
    read_topology_info,
)
from openmm.app import GromacsGroFile, GromacsTopFile

from pathgennie.core.progress import DEFAULT_ESCAPE_METRIC
from pathgennie.core.strategy import resolve_profile
from pathgennie.utils.config import load_config

from .engine import derive_context_seed
from .pg_omm import PathGennieMD


def build_simulation(
    prmtop_path: Path,
    inpcrd_path: Path,
    *,
    temperature: float,
    timestep_ps: float,
    friction_per_ps: float,
    platform_name: str = "CPU",
    plumed_file: str | None = None,
    seed: int | None = None,
) -> Simulation:
    """Build the primary Simulation. ``seed`` (when not ``None``) seeds the
    Langevin integrator with ``derive_context_seed(seed, 0)`` before the Context
    is created, so a one-worker run is reproducible (OpenMM cannot re-seed a live
    Context)."""
    if prmtop_path.suffix in {".top", ".itp"} or inpcrd_path.suffix == ".gro":
        gro = GromacsGroFile(str(inpcrd_path))
        top = GromacsTopFile(
            str(prmtop_path),
            periodicBoxVectors=gro.getPeriodicBoxVectors()
        )
        system = top.createSystem(
            nonbondedMethod=PME,
            nonbondedCutoff=1.0 * unit.nanometer,
            constraints=HBonds,
        )
        positions = gro.positions
        box_vectors = gro.getPeriodicBoxVectors()
    else:
        top = AmberPrmtopFile(str(prmtop_path))
        crd = AmberInpcrdFile(str(inpcrd_path))
        system = top.createSystem(
            nonbondedMethod=PME,  # type: ignore
            nonbondedCutoff=1.0 * unit.nanometer,  # type: ignore
            constraints=HBonds,
        )
        positions = crd.positions
        box_vectors = crd.boxVectors

    if plumed_file is not None:
        import openmmplumed
        with open(plumed_file, "r") as f:
            script = f.read()
        system.addForce(openmmplumed.PlumedForce(script))
    integrator = LangevinMiddleIntegrator(
        temperature * unit.kelvin,  # type: ignore
        friction_per_ps / unit.picosecond,  # type: ignore
        timestep_ps * unit.picoseconds,  # type: ignore
    )
    if seed is not None:
        integrator.setRandomNumberSeed(derive_context_seed(seed, 0))
    platform = Platform.getPlatformByName(platform_name)
    simulation = Simulation(top.topology, system, integrator, platform)
    simulation.context.setPositions(positions)
    if box_vectors is not None:
        simulation.context.setPeriodicBoxVectors(*box_vectors)  # type: ignore
    return simulation


def _run(case_dir: Path, config_name: str, stop, stack) -> None:
    case_dir = case_dir.resolve()
    os.chdir(case_dir)
    cfg_model = load_config(case_dir / config_name)
    cfg = cfg_model.model_dump(exclude_none=True)

    workdir = resolve_case_path(case_dir, cfg.get("workdir", "pathgennie_openmm_run"))
    output_dir = workdir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    openmm_cfg = cfg["openmm"]
    pg_cfg = resolve_profile(cfg["pathgennie"])
    topology = resolve_case_path(case_dir, openmm_cfg["topology"])
    initial_restart = resolve_case_path(case_dir, openmm_cfg["initial_restart"])

    missing = [str(path) for path in (topology, initial_restart) if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required input file(s): " + ", ".join(missing))

    # Gromacs or Amber topology info parsing
    if topology.suffix in {".top", ".itp"} or initial_restart.suffix == ".gro":
        topology_info = read_topology_info(initial_restart)
    else:
        topology_info = parse_prmtop(topology)

    # A .gro coordinate file carries no masses, so read_topology_info returns
    # placeholders. Recover the real ones from the topology, or a mass-weighted CV
    # would silently degrade to an unweighted centroid.
    if topology_info.get("masses_are_placeholder"):
        real_masses = read_masses_from_topology(topology)
        expected = len(topology_info.get("atom_names", []))
        if real_masses is not None and (expected == 0 or real_masses.size == expected):
            topology_info["masses"] = real_masses
            topology_info["masses_are_placeholder"] = False

    temperature = float(pg_cfg.get("temperature", 300.0))
    md_cfg = cfg.get("md", {})

    proj_fn = load_function(case_dir, cfg["projection"]["module"], cfg["projection"]["function"])
    conv_fn = load_function(case_dir, cfg["convergence"]["module"], cfg["convergence"]["function"])

    projection_args = {
        key: value for key, value in cfg.get("projection", {}).items() if key not in {"module", "function", "reference", "periodic"}
    }
    convergence_args = {
        key: value for key, value in cfg.get("convergence", {}).items() if key not in {"module", "function"}
    }
    projection_args = enrich_args(projection_args, topology_info)
    convergence_args = enrich_args(convergence_args, topology_info)

    if topology.suffix in {".top", ".itp"} or initial_restart.suffix == ".gro":
        initial_coords = FrameCoords(read_gro_coords(initial_restart), read_gro_box(initial_restart))
    else:
        initial_coords = FrameCoords(read_rst7_coords(initial_restart), read_rst7_box(initial_restart))

    initial_cv = call_with_box(proj_fn, initial_coords, **projection_args)
    print(f"Initial CV: {initial_cv}")

    mode = pg_cfg.get("mode", "target")
    target_projection = None
    if mode == "target":
        if "target_projection" not in pg_cfg:
            raise ValueError("pathgennie.mode is 'target', but pathgennie.target_projection is missing")
        target_projection = np.asarray(pg_cfg["target_projection"], dtype=float)
        if target_projection.ndim == 0:
            target_projection = target_projection.reshape(1)

    # Seed the primary integrator only when the run is reproducible (default: a seed is set).
    reproducible_md = pg_cfg.get("reproducible_md")
    if reproducible_md is None:
        reproducible_md = pg_cfg.get("seed") is not None
    primary_seed = pg_cfg.get("seed") if reproducible_md else None

    system_file = cfg.get("system", {}).get("system_file")
    if system_file is not None:
        system_file_path = resolve_case_path(case_dir, system_file)
        if system_file_path.exists():
            print(f"Loading custom system builder from {system_file_path}...")
            make_system_fn = load_function(case_dir, system_file_path.stem, "make_system")
            
            if topology.suffix in {".top", ".itp"} or initial_restart.suffix == ".gro":
                gro = GromacsGroFile(str(initial_restart))
                top = GromacsTopFile(
                    str(topology),
                    periodicBoxVectors=gro.getPeriodicBoxVectors()
                )
                positions = gro.positions
                box_vectors = gro.getPeriodicBoxVectors()
            else:
                top = AmberPrmtopFile(str(topology))
                crd = AmberInpcrdFile(str(initial_restart))
                positions = crd.positions
                box_vectors = crd.boxVectors

            timestep_ps = float(md_cfg.get("timestep_ps", 0.002))
            system, integrator = make_system_fn(
                top,
                temp=temperature,
                dt=timestep_ps,
                pressure=float(md_cfg.get("pressure", 1.0))
            )
            
            if primary_seed is not None and hasattr(integrator, "setRandomNumberSeed"):
                integrator.setRandomNumberSeed(derive_context_seed(primary_seed, 0))
            platform_name = openmm_cfg.get("platform", "CUDA")
            platform = Platform.getPlatformByName(platform_name)
            simulation = Simulation(top.topology, system, integrator, platform)
            simulation.context.setPositions(positions)
            if box_vectors is not None:
                simulation.context.setPeriodicBoxVectors(*box_vectors)  # type: ignore
        else:
            raise FileNotFoundError(f"Custom system file not found: {system_file_path}")
    else:
        timestep_ps = float(md_cfg.get("timestep_ps", 0.001))
        simulation = build_simulation(
            topology,
            initial_restart,
            temperature=temperature,
            timestep_ps=timestep_ps,
            friction_per_ps=float(md_cfg.get("friction_per_ps", 1.0)),
            platform_name=openmm_cfg.get("platform", "CUDA"),
            plumed_file=md_cfg.get("plumed_file", None),
            seed=primary_seed,
        )

    restart_from = pg_cfg.get("restart_from")
    restart_state_path = resolve_case_path(case_dir, restart_from) if restart_from else None
    if restart_state_path is not None and not restart_state_path.exists():
        raise FileNotFoundError(f"pathgennie.restart_from not found: {restart_state_path}")
    restart_name = cfg.get("output", {}).get("restart", "restart.xml")
    restart_path = output_dir / restart_name if restart_name else None
    check_restart_from(restart_state_path, restart_path)

    equilibration_steps = int(md_cfg.get("equilibration_steps", 0))
    if restart_state_path is not None and equilibration_steps > 0:
        print("restart_from is set: skipping equilibration (the restart state is used as-is)")
        equilibration_steps = 0
    if equilibration_steps > 0:
        print(f"Running {equilibration_steps} equilibration steps...")
        from openmm.app import StateDataReporter
        import sys
        
        # Add a reporter to show progress during equilibration every 10% of the steps
        report_freq = max(1, equilibration_steps // 10)
        reporter = StateDataReporter(sys.stdout, report_freq, step=True, potentialEnergy=True, temperature=True, speed=True)
        simulation.reporters.append(reporter)
        
        simulation.step(equilibration_steps)
        
        # Remove the reporter so it doesn't clutter PathGennie's output
        simulation.reporters.remove(reporter)

    initial_pos = simulation.context.getState(getPositions=True).getPositions()
    
    if equilibration_steps > 0:
        # Re-evaluate the CV after equilibration
        eq_state = simulation.context.getState(getPositions=True)
        pos_array = eq_state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        eq_box = (eq_state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom)
                  if simulation.system.usesPeriodicBoundaryConditions() else None)
        eq_cv = call_with_box(proj_fn, FrameCoords(pos_array, eq_box), **projection_args)
        print(f"Equilibrated CV: {eq_cv}")

    trajectory_path = output_dir / cfg.get("output", {}).get("trajectory", "reactive_path.dcd")
    metrics_path = output_dir / cfg.get("output", {}).get("metrics", "metrics.csv")
    overwrite = pg_cfg.get("overwrite", False)
    checkpoint_path = pg_cfg.get("checkpoint_path")

    is_resuming = False
    if checkpoint_path:
        from pathgennie.core.storage import HDF5Storage
        if HDF5Storage.load_checkpoint(checkpoint_path) is not None:
            is_resuming = True

    if not overwrite and not is_resuming:
        existing = [p for p in [trajectory_path, metrics_path] if p.exists()]
        if checkpoint_path and Path(checkpoint_path).exists():
            existing.append(Path(checkpoint_path))
        if existing:
            names = ", ".join(str(p) for p in existing)
            raise FileExistsError(
                f"Output file(s) already exist: {names}. "
                f"Set 'overwrite: true' in pathgennie config to overwrite, or remove existing files."
            )

    # Physical time between saved frames: each saved cycle spans tau1 + tau2
    # integrator steps, and frames are kept every save_freq cycles.
    save_freq = int(pg_cfg.get("save_freq", 1))
    if pg_cfg.get("save_subframes", False):
        trajectory_dt = pg_cfg.get("subframe_stride", 1) * timestep_ps
    else:
        trajectory_dt = save_freq * (pg_cfg["tau1_steps"] + pg_cfg["tau2_steps"]) * timestep_ps
    wrap_pbc = bool(cfg.get("output", {}).get("wrap_pbc", False))

    # Opt-in (pathgennie.stop_signal): the handler only sets a flag the driver checks
    # between cycles; the run then finalises normally and exits 128+signum at the end.
    stack.enter_context(stop_on_signal(pg_cfg.get("stop_signal"), stop))

    runner = PathGennieMD(
        simulation=simulation,
        projection_fn=proj_fn,
        projection_args=projection_args,
        mode=mode,
        target_projection=target_projection,
        convergence_fn=conv_fn,
        convergence_args=convergence_args,
        escape_metric=pg_cfg.get("escape_metric", DEFAULT_ESCAPE_METRIC),
        periodic=cfg.get("projection", {}).get("periodic"),
        temperature=temperature,
        sigma=pg_cfg.get("sigma", 0.05),
        seed=pg_cfg.get("seed"),
        # Concurrent walkers per card ("auto" sizes from cores + free GPU memory);
        # `devices` lists the cards (logical indices within CUDA_VISIBLE_DEVICES):
        # one -> that card, several -> one Context pool per card.
        workers_per_device=pg_cfg.get("workers_per_device", pg_cfg.get("tau1_workers", 1)),
        devices=pg_cfg.get("devices"),
        save_subframes=pg_cfg.get("save_subframes", False),
        subframe_stride=pg_cfg.get("subframe_stride", 1),
        checkpoint_freq=pg_cfg.get("checkpoint_freq", 0),
        reproducible_md=pg_cfg.get("reproducible_md"),
        driver_options=dict(
            **scheme_options(pg_cfg),
            **selection_options(pg_cfg),
            **output_options(
                pg_cfg, restart_path=restart_path, stop_event=stop.event,
                flush_fn=make_output_flusher(trajectory_path, metrics_path, topology_info,
                                             dt=trajectory_dt, wrap_pbc=wrap_pbc),
            ),
            cycle_logger=build_cycle_logger(
                cfg, output_dir, lambda m, f: load_function(case_dir, m, f),
                append=is_resuming, enrich=lambda a: enrich_args(a, topology_info),
            ),
        ),
    )
    downstream = pg_cfg.get("downstream")
    result = runner.run(
        initial_pos=initial_pos,
        tau1=pg_cfg["tau1_steps"],
        tau2=pg_cfg["tau2_steps"],
        max_trial=pg_cfg["max_trial"],
        max_cycle=pg_cfg["max_cycle"],
        save_freq=pg_cfg.get("save_freq", 1),
        verbosity=pg_cfg.get("verbosity", 1),
        collect_seeds=bool(downstream),
        checkpoint_path=checkpoint_path,
        checkpoint_freq=pg_cfg.get("checkpoint_freq", 0),
        restart_state=restart_state_path,
    )
    stop.stopped_early = runner.driver.stopped_early
    seed_handles = None
    if downstream:
        trajectory, metrics, seed_handles = result
    else:
        trajectory, metrics = result
    # A stop before the first cycle completed leaves no frames to write.
    if len(trajectory) > 0:
        if wrap_pbc:
            trajectory = wrap_frames_pbc(trajectory, topology_info)
        atomic_write(trajectory_path,
                     lambda t: write_trajectory(t, topology_info, trajectory, dt=trajectory_dt))
    else:
        print("No cycle completed: no trajectory written")
    atomic_write(metrics_path, lambda t: write_metrics_csv(t, metrics))

    if downstream and stop.cut_short:
        print("Stopped by signal: skipping the downstream stage")
    elif downstream:
        from pathgennie.sampling.runner import make_scalar_cv, run_downstream
        stage_cfg = dict(cfg.get(downstream, {}))
        component = stage_cfg.pop("cv_component", 0)
        scalar_cv = make_scalar_cv(proj_fn, projection_args, component)
        run_downstream(
            downstream, stage_cfg, engine=runner.engine, traj=trajectory, metrics=metrics,
            seed_handles=seed_handles, scalar_cv_fn=scalar_cv, output_dir=output_dir,
            executor=getattr(runner, "executor", None),
        )
    print(f"Saved frames: {len(trajectory)}")
    print(f"Metric samples: {len(metrics)}")
    print(f"Reactive path: {trajectory_path}")
    print(f"Metrics: {metrics_path}")


def run(case_dir: Path, config_name: str = "input.yaml") -> None:
    run_with_stop_signal(_run, case_dir, config_name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=Path.cwd(), help="Directory containing input.yaml")
    parser.add_argument("--config", default="input.yaml", help="YAML config name inside the case directory")
    args = parser.parse_args()
    run(args.case, args.config)


if __name__ == "__main__":
    main()
