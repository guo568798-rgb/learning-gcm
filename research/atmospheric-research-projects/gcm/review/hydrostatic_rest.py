"""Resting dry atmosphere over analytic terrain using the original learning-gcm core.

Usage: python hydrostatic_rest.py --model-root /path/to/learning-gcm --output results
Research test code only. The original model is loaded separately.
"""
import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np


COMMIT = "0aaaaf819a9c436fee6375aa2f7ea05de9fac78c"
BLOBS = {
    "learning_gcm/__init__.py": "a167ec9eeb04bfd18de861875cba5206ea0f71d7",
    "learning_gcm/dynamics.py": "1ee1d189803c90cd1872deb3e9d6aaf4babcf7ad",
    "learning_gcm/primitive.py": "f459f157e78efe267b1991b09c3e40e7ad04ceaa",
}


def audit_source(root):
    matches = {}
    for path, expected in BLOBS.items():
        raw = (root / path).read_bytes()
        # git autocrlf may change working-tree EOL without changing the Git blob.
        canonical = raw.replace(b"\r\n", b"\n")
        actual = hashlib.sha1(b"blob " + str(len(canonical)).encode() + b"\0" + canonical).hexdigest()
        if expected != actual:
            raise RuntimeError(f"Unexpected upstream source {path}: {actual} vs {expected}")
        matches[path] = actual
    return matches


def rows_to_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("hydrostatic_results"))
    parser.add_argument("--quick", action="store_true", help="small subset for smoke testing")
    args = parser.parse_args()
    root = args.model_root.resolve()
    blobs = audit_source(root)
    sys.path.insert(0, str(root))
    from learning_gcm.primitive import PrimitiveCore

    T = 280.0
    dt = 600
    levels = 3
    tendencies, histories = [], []
    truncations = (5, 12) if args.quick else (5, 8, 12, 16, 21, 28)
    hours = 1 if args.quick else 24
    for trunc in truncations:
        flat = PrimitiveCore(truncation=trunc, levels=levels, dissipation_days=np.inf)
        grid = flat.grid
        lat0, lon0 = np.deg2rad((45., 37.))
        lat = grid.latitude[:, None]
        lon = grid.longitude[None, :]
        costheta = np.sin(lat)*np.sin(lat0) + np.cos(lat)*np.cos(lat0)*np.cos(lon-lon0)
        for power, height in [(4, 0.), (4, 500.), (4, 2000.), (10, 500.), (10, 2000.)]:
            # Bell on the sphere spans degrees 0..power. h is the continuum peak.
            terrain = height * ((1 + costheta) / 2)**power
            core = PrimitiveCore(truncation=trunc, levels=levels, dissipation_days=np.inf,
                                 surface_geopotential=flat.gravity*terrain)
            denom_xy = core._gradient(core._topography)
            base_rms = float(np.sqrt(grid.area_mean(denom_xy[0]**2 + denom_xy[1]**2)))
            effective_phi = core._synthesize(core._topography)
            for init in ["analytic", "native_terrain", "uniform_ps"] if height else ["analytic"]:
                phi = flat.gravity * terrain if init == "analytic" else effective_phi
                ps = core.reference_pressure * np.exp(-phi / (core.rd*T))
                if init == "uniform_ps":
                    ps = np.full_like(ps, core.reference_pressure)
                state = core.from_fields(0., 0., T, 0., ps)
                f = core.fields(state)
                rate = core.tendency(state)
                ux, uy = core._wind(rate)
                mag2 = ux**2 + uy**2
                a_rms = math.sqrt(float(grid.area_mean(np.mean(mag2, axis=0))))
                mean_pressure = grid.area_mean(f["surface_pressure"])
                key = {"truncation": trunc, "nlat": grid.nlat, "nlon": grid.nlon, "levels": levels,
                       "bell_power": power, "peak_height_m": height, "pressure_initialization": init}
                tendencies.append(dict(key, terrain_projection_rms_m=math.sqrt(float(grid.area_mean(
                    (effective_phi/core.gravity-terrain)**2))),
                    pressure_projection_rms_pa=math.sqrt(float(grid.area_mean((f["surface_pressure"]-ps)**2))),
                    terrain_gradient_rms_m_s2=base_rms, wind_acceleration_rms_m_s2=a_rms,
                    peak_wind_acceleration_m_s2=float(np.sqrt(mag2.max())),
                    fraction_of_unbalanced_force=(a_rms / base_rms if base_rms else None)))
                if init != "analytic" or not ((height == 2000. and power == 10) or (height == 0. and trunc == 12)):
                    continue
                # No hyperdiffusion. Otherwise the resting pressure profile is damped
                # and pressure-gradient error cannot be isolated.
                old = None
                for step in range(hours * 3600 // dt + 1):
                    if step % (3600//dt) == 0:
                        fields = core.fields(state)
                        speed2 = fields["u"]**2 + fields["v"]**2
                        histories.append(dict(key, time_h=step*dt/3600, step_s=dt,
                            wind_rms_m_s=math.sqrt(float(grid.area_mean(np.mean(speed2, axis=0)))),
                            peak_wind_m_s=float(np.sqrt(speed2.max())),
                            mass_drift_pa=float(grid.area_mean(fields["surface_pressure"])-mean_pressure),
                            temperature_departure_max_k=float(np.max(np.abs(fields["temperature"]-T)))))
                    if step < hours * 3600 // dt:
                        state, old = core.step(state, old, dt)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    rows_to_csv(out/"initial_tendencies.csv", tendencies)
    rows_to_csv(out/"resting_histories.csv", histories)
    metadata = dict(git_commit=COMMIT, upstream="https://github.com/guo568798-rgb/learning-gcm",
                    source_blob_sha1=blobs, python=platform.python_version(), numpy=np.__version__,
                    truncations=truncations, hours_integrated=hours, temperature_k=T, levels=levels,
                    dt_s=dt, filter_strength=flat.filter_strength, dissipation="off",
                    gradient_relative_definition="rms(wind tendency)/rms(gradient of resolved terrain geopotential)",
                    validation={})
    # Error bounds allow ordinary FP differences across numpy/BLAS versions.
    flat_max = max(r["wind_acceleration_rms_m_s2"] for r in tendencies if not r["peak_height_m"])
    control_error = max(abs(r["fraction_of_unbalanced_force"]-1) for r in tendencies
                        if r["pressure_initialization"] == "uniform_ps")
    drift_max = max(abs(r["mass_drift_pa"]) for r in histories)
    assert flat_max < 5e-12, flat_max
    assert control_error < 1e-7, control_error
    assert drift_max < 1e-5, drift_max
    metadata["validation"] = dict(flat_max_acceleration_m_s2=flat_max,
                                  uniform_pressure_force_relative_error_max=control_error,
                                  absolute_mean_pressure_drift_max_pa=drift_max)
    (out/"run_metadata.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    print(f"{len(tendencies)} tendencies, {len(histories)} hourly snapshots; checks passed")


if __name__ == "__main__":
    main()
