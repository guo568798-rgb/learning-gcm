"""Verify a model-diagnosed 2 m air temperature against daily WeatherBench 2 ERA5 analyses."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learning_gcm.dynamics import SpectralGrid
from learning_gcm.experiment_data import AreaRemap, CASES, WB_STORE, paired_rmse
from learning_gcm.near_surface import (
    ICE_THERMAL_ROUGHNESS_M, LAND_THERMAL_ROUGHNESS_M, WATER_THERMAL_ROUGHNESS_M, air_temperature_2m,
)
from tools.forecast_era5 import forecast
from tools.prepare_precipitation import Store


def truth_fields(inputs, root, grid):
    store = Store(WB_STORE, Path(root) / "cache" / "wb2")
    var = "2m_temperature"
    spec = store.specification(var, ["time", "longitude", "latitude"])
    calendar = store.specification("time", ["time"])
    if (store.meta[var + "/.zattrs"]["units"] != "K"
            or store.meta["time/.zattrs"]["units"] != "hours since 1959-01-01"
            or spec["shape"][1:] != spec["chunks"][1:]):
        raise ValueError("unexpected WeatherBench 2 archive units or layout")
    lat, lon = (store.chunk(key, 0) for key in ("latitude", "longitude"))
    if not (np.array_equal(lat, inputs["latitude"]) and np.array_equal(lon, inputs["longitude"])):
        raise ValueError("source verification grid differs from the forecast inputs")
    leads = inputs["lead_hours"]
    if not np.array_equal(leads, np.arange(0, 241, 24)):
        raise ValueError("expected daily lead times to day ten")
    start = np.datetime64(str(inputs["start_utc"]), "h")
    hours = int((start - np.datetime64("1959-01-01T00", "h")).astype(int)) + leads
    if np.any(hours % 6):
        raise ValueError("initial time is outside the six-hour WeatherBench schedule")
    indices = hours // 6
    for block in np.unique(indices // calendar["chunks"][0]):
        selected = indices // calendar["chunks"][0] == block
        actual = store.chunk("time", block)[indices[selected] % calendar["chunks"][0]]
        if not np.array_equal(actual, hours[selected]):
            raise ValueError("WeatherBench valid-time coordinates differ from the requested dates")
    native = np.empty((len(leads), len(lat), len(lon)))
    width = spec["chunks"][0]
    for block in np.unique(indices // width):
        selected = indices // width == block
        native[selected] = store.chunk(var, block, 0, 0)[indices[selected] % width].swapaxes(-1, -2)
    if not np.array_equal(native[0], inputs[var], equal_nan=True):
        raise ValueError("the 2 m analysis at zero lead differs from the initialization bundle")
    return AreaRemap(lat, lon, grid)(native), dict(sorted(store.hashes.items()))


def save_verification(case, root, out, direct, nudged, parameters):
    """Score ordered 0..240 h model T2m fields and store a single paired record."""
    root, out = Path(root), Path(out)
    direct_file, spinup_file = root / (case + ".npz"), root / (case + "-spinup.npz")
    grid = SpectralGrid(parameters["truncation"])
    direct, nudged = np.asarray(direct), np.asarray(nudged)
    with np.load(direct_file, allow_pickle=False) as inputs:
        truth, hashes = truth_fields(inputs, root, grid)
        start = np.datetime64(str(inputs["start_utc"]), "h")
        leads = inputs["lead_hours"]
        if str(start) != CASES[case] or str(inputs["case"]) != case or np.datetime64(parameters["start"], "h") != start:
            raise ValueError("forecast and verifying case start times differ")
        if direct.shape != truth.shape or nudged.shape != truth.shape:
            raise ValueError("expected an ordered 2 m field at each of the eleven daily lead times")
        rows = []
        base = truth[0]
        for i, lead in enumerate(leads):
            valid = np.isfinite(direct[i]) & np.isfinite(nudged[i]) & np.isfinite(truth[i]) & np.isfinite(base)
            a = paired_rmse(direct[i], truth[i], base, grid.weights, valid)
            b = paired_rmse(nudged[i], truth[i], base, grid.weights, valid)
            rows.append(dict(lead_hours=int(lead), valid_utc=str(start + np.timedelta64(int(lead), "h")),
                             direct_rmse_K=a["model_rmse"], nudged_rmse_K=b["model_rmse"],
                             persistence_rmse_K=a["persistence_rmse"], fraction_of_globe=a["fraction_of_globe"],
                             grid_cells=a["grid_cells"]))
    record = dict(case=case, variable="air_temperature_at_2m", units="K", source=WB_STORE,
                  start_utc=str(start), parameters=parameters, grid=[grid.nlat, grid.nlon],
                  verification_mask="intersection_of_direct_nudged_verifying_analysis_and_initial_analysis",
                  method="neutral_log_height_surface_referenced_potential_temperature",
                  thermal_roughness_m=dict(land=LAND_THERMAL_ROUGHNESS_M, open_water=WATER_THERMAL_ROUGHNESS_M,
                                           consolidated_ice=ICE_THERMAL_ROUGHNESS_M),
                  source_chunk_sha256=hashes, forecast_input_sha256=sha256(direct_file.read_bytes()).hexdigest(),
                  spinup_input_sha256=sha256(spinup_file.read_bytes()).hexdigest(), daily_verification=rows)
    out.mkdir(parents=True, exist_ok=True)
    target = out / ("near-surface-" + case + ".json")
    target.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(target, flush=True)
    return record


def run(case, root, out):
    root = Path(root)
    direct_file, spinup_file = root / (case + ".npz"), root / (case + "-spinup.npz")
    with np.load(direct_file, allow_pickle=False) as inputs, np.load(spinup_file, allow_pickle=False) as history:
        predictions = []
        for initial_history in (None, history):
            daily = {}

            def diagnose(lead, model, state, fields):
                daily[lead] = air_temperature_2m(state.surface, fields["temperature"][-1], model.core.sigma[-1])

            result = forecast(inputs, 21, 8, 1200, 414.0, history=initial_history, on_daily=diagnose)
            leads = inputs["lead_hours"]
            if sorted(daily) != list(leads):
                raise ValueError("missing diagnostic lead time")
            predictions.append(np.stack([daily[int(lead)] for lead in leads]))
    return save_verification(case, root, out, predictions[0], predictions[1], result["parameters"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="prepared ERA5 and spin-up input directory")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--case", action="append", choices=CASES)
    args = parser.parse_args()
    for case in args.case or CASES:
        run(case, args.data, args.out)


if __name__ == "__main__":
    main()
