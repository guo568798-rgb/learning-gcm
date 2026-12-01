"""Run direct and nudged ERA5 forecasts, then verify ten daily precipitation accumulations."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learning_gcm.dynamics import SpectralGrid
from learning_gcm.experiment_data import CASES
from learning_gcm.precipitation import score_day
from tools.forecast_era5 import forecast


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(case, analyses, direct, nudged):
    grid = SpectralGrid(21)
    start = np.datetime64(CASES[case], "h")
    leads = np.asarray(analyses["lead_hours"])
    dates = np.asarray(analyses["valid_utc"]).astype("datetime64[h]")
    grid_shape = (grid.nlat, grid.nlon)
    if (str(analyses["case"]) != case or np.datetime64(str(analyses["start_utc"]), "h") != start
            or int(analyses["truncation"]) != 21
            or not np.array_equal(leads, np.arange(0, 241, 6))
            or not np.array_equal(dates, start + leads.astype("timedelta64[h]"))
            or not np.allclose(analyses["latitude"], np.rad2deg(grid.latitude))
            or not np.allclose(analyses["longitude"], np.rad2deg(grid.longitude))):
        raise ValueError("verification bundle disagrees with the case, times or T21 Gaussian grid")
    truth, thresholds, p1 = analyses["precip24_mm"], analyses["wet_threshold_mm"], analyses["dry_fraction"]
    direct, nudged = np.asarray(direct), np.asarray(nudged)
    if (truth.shape != (len(leads), *grid_shape) or thresholds.shape != truth.shape or p1.shape != grid_shape
            or direct.shape != (10, *grid_shape) or nudged.shape != direct.shape):
        raise ValueError("unexpected daily model rainfall or verification bundle dimensions")
    # Start the first forecast accumulation at issue time, after any initialization cycles.
    baseline = truth[0]
    report = {
        "case": case, "issue_utc": str(start), "parameters": {
            "truncation": 21, "levels": 8, "dt_seconds": 1200, "steps_per_accumulation": 72,
            "co2_ppm": 414.0, "accumulation_hours": 24, "grid_shape": list(grid_shape)},
        "verification_mask": "shared direct, nudged, persistence, analysis, valid climatology; 0.10 < p1 < 0.85",
        "persistence_window_utc": [str(start-np.timedelta64(24, "h")), str(start)],
        "persistence_amount_sha256_f64le": hashlib.sha256(np.ascontiguousarray(baseline, dtype="<f8")).hexdigest(),
        "daily_verification": [],
    }
    for day in range(1, 11):
        i = 4*day
        fields = {"direct": direct[day-1], "nudged": nudged[day-1], "persistence": baseline}
        scores = score_day(fields, truth[i], thresholds[i], p1, grid.weights)
        report["daily_verification"].append({"lead_hours": int(leads[i]), "valid_utc": str(dates[i]), **scores})
    return report


def save_verification(case, data_dir, out, direct, nudged):
    inputs = {"initialization": data_dir/f"{case}.npz", "spinup": data_dir/f"{case}-spinup.npz",
              "rain_and_climatology": data_dir/f"{case}-precip.npz"}
    with np.load(inputs["rain_and_climatology"], allow_pickle=False) as analyses:
        report = verify(case, analyses, direct, nudged)
    report["input_sha256"] = {name: file_hash(path) for name, path in inputs.items()}
    out.mkdir(exist_ok=True, parents=True)
    path = out/f"precipitation-{case}.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return path


def run_case(case, data_dir, out):
    if not (data_dir/f"{case}-precip.npz").is_file():
        raise FileNotFoundError(f"missing precipitation verification bundle for {case}")
    direct, nudged = [], []
    with np.load(data_dir/f"{case}.npz", allow_pickle=False) as data:
        forecast(data, 21, 8, 1200, 414., daily_rain=direct)
        with np.load(data_dir/f"{case}-spinup.npz", allow_pickle=False) as history:
            forecast(data, 21, 8, 1200, 414., history=history, daily_rain=nudged)
    return save_verification(case, data_dir, out, direct, nudged)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", action="append", choices=CASES, help="repeat to select multiple cases")
    args = parser.parse_args()
    for case in args.case or CASES:
        print(run_case(case, args.data, args.out), flush=True)


if __name__ == "__main__":
    main()
