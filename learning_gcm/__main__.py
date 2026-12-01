"""Run a spherical vorticity experiment and save a portable restart."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np

from .dynamics import SpectralGrid


RESTART_VERSION = 1


def initialize(grid, case):
    state = grid.rossby_wave()
    if case == "interacting":
        state += grid.rossby_wave(degree=6, order=2, amplitude=8e-6)
    return state


def read_restart(path):
    with path.open("rb") as stream, np.load(stream, allow_pickle=False) as restart:
        version = restart["version"].item()
        if version != RESTART_VERSION:
            raise ValueError(f"Unsupported restart version {version}")
        truncation = restart["truncation"].item()
        if truncation != 21:
            raise ValueError("This experiment runner expects T21 restarts")
        case = str(restart["case"].item())
        elapsed = float(restart["time_seconds"].item())
        if case not in {"rossby", "interacting"} or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("Invalid restart metadata")
        grid = SpectralGrid(truncation=21, radius=restart["radius_m"].item(),
                            rotation=restart["rotation_rad_s"].item())
        state = restart["vorticity"]
    if (state.shape != grid.shape or state.dtype != np.complex128
            or not np.isfinite(state).all() or np.any(np.tril(state, -1))
            or np.any(state[0].imag) or state[0, 0] != 0):
        raise ValueError("Invalid spherical vorticity coefficients")
    return grid, case, elapsed, state


def experiment(grid, case, initial_time, state, steps, dt, destination):
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}. Choose a new run directory.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    initial = grid.synthesize(state)
    rows = [dict(time_seconds=initial_time, **grid.diagnostics(state))]
    for step in range(1, steps + 1):
        state = grid.step(state, dt)
        if not np.isfinite(state).all():
            raise ValueError(f"Non-finite vorticity at step {step}; try a shorter time step")
        rows.append(dict(time_seconds=initial_time + step * dt, **grid.diagnostics(state)))
    final_time = rows[-1]["time_seconds"]
    final = grid.synthesize(state)
    u, v = grid.winds(state)
    def relative_change(key):
        return float(rows[-1][key] / rows[0][key] - 1) if rows[0][key] else None

    summary = {
        "case": case, "truncation": grid.truncation, "nlat": grid.nlat, "nlon": grid.nlon,
        "initial_time_seconds": initial_time, "time_seconds": final_time,
        "steps": steps, "dt_seconds": dt,
        "relative_kinetic_energy_change": relative_change("mean_kinetic_energy"),
        "relative_absolute_enstrophy_change": relative_change("absolute_enstrophy"),
        "max_wind_m_s": float(rows[-1]["max_wind"]),
    }
    if case == "rossby":
        expected = grid.synthesize(grid.rossby_wave(time=final_time))
        summary["relative_vorticity_rms_error"] = float(np.sqrt(
            grid.area_mean((final - expected) ** 2) / grid.area_mean(expected ** 2)
        ))
        # The order-three wave repeats every 120 degrees. Report its principal displacement.
        initial_mode = grid.rossby_wave(time=initial_time)[3, 4]
        summary["crest_displacement_deg_east_mod_120"] = float(
            -np.rad2deg(np.angle(state[3, 4] / initial_mode)) / 3
        )
    with TemporaryDirectory(dir=destination.parent) as tmp:
        output = Path(tmp) / "run"
        output.mkdir()
        np.savez_compressed(
            output / "fields.npz", latitude_deg=np.rad2deg(grid.latitude),
            longitude_deg=np.rad2deg(grid.longitude), initial_vorticity_s_inv=initial,
            final_vorticity_s_inv=final, final_east_wind_m_s=u, final_north_wind_m_s=v,
        )
        np.savez_compressed(
            output / "restart.npz", version=RESTART_VERSION, case=case,
            truncation=grid.truncation, time_seconds=final_time, vorticity=state,
            radius_m=grid.radius, rotation_rad_s=grid.rotation,
        )
        with (output / "diagnostics.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (output / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        output.rename(destination)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Advance a single-layer atmosphere on a rotating sphere.")
    parser.add_argument("--case", choices=("rossby", "interacting"), help="initial condition; default: rossby")
    parser.add_argument("--steps", type=int, default=96, help="number of RK4 steps (default: 96)")
    parser.add_argument("--dt", type=float, default=900, help="step duration in seconds (default: 900)")
    parser.add_argument("--restart", type=Path, help="continue from a saved restart.npz")
    parser.add_argument("--out", type=Path, required=True, help="a new directory for this run")
    args = parser.parse_args(argv)
    if args.steps < 1 or not math.isfinite(args.dt) or args.dt <= 0:
        parser.error("steps and dt must be positive, and dt must be finite")
    if args.restart and args.case:
        parser.error("the restart already determines the case")
    try:
        if args.restart:
            grid, case, initial_time, state = read_restart(args.restart)
        else:
            grid, case, initial_time = SpectralGrid(), args.case or "rossby", 0.0
            state = initialize(grid, case)
        result = experiment(grid, case, initial_time, state, args.steps, args.dt, args.out)
    except (OSError, ValueError, KeyError, BadZipFile, EOFError) as error:
        parser.exit(1, f"Run failed: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
