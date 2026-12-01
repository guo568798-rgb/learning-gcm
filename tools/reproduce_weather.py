"""Prepare and verify ERA5 cases, integrating each direct and nudged forecast only once."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learning_gcm.dynamics import SpectralGrid
from learning_gcm.experiment_data import CASES
from learning_gcm.near_surface import air_temperature_2m
from tools.forecast_era5 import common_scores, forecast, save_forecast
from tools.forecast_near_surface import save_verification as save_air_temperature
from tools.forecast_precipitation import save_verification as save_precipitation
from tools.prepare_experiment_data import get_era5
from tools.prepare_precipitation import prepare as prepare_rain


def integrate(data, history):
    samples, rain, near_surface = [], [], []

    def observe(lead, model, state, fields):
        if lead != 24*len(near_surface):
            raise ValueError("unexpected forecast output time")
        near_surface.append(air_temperature_2m(state.surface, fields["temperature"][-1], model.core.sigma[-1]))

    report = forecast(data, 21, 8, 1200, 414.0, history=history, samples=samples,
                      daily_rain=rain, on_daily=observe)
    return report, samples, rain, near_surface


def verify_case(case, inputs, output):
    source, spin = inputs/f"{case}.npz", inputs/f"{case}-spinup.npz"
    with np.load(source, allow_pickle=False) as data, np.load(spin, allow_pickle=False) as history:
        direct, ds, direct_rain, direct_t2m = integrate(data, None)
        nudged, ns, nudged_rain, nudged_t2m = integrate(data, history)
    common_scores(direct, nudged, ds, ns, SpectralGrid(21).weights)
    for result in (direct, nudged):
        save_forecast(result, source, spin, output)
    save_air_temperature(case, inputs, output, direct_t2m, nudged_t2m, direct["parameters"])
    save_precipitation(case, inputs, output, direct_rain, nudged_rain)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="output directory for verification/")
    parser.add_argument("--data", type=Path, help="input cache; defaults to OUT/inputs")
    parser.add_argument("--prepared", action="store_true", help="use previously prepared input bundles")
    parser.add_argument("--case", action="append", choices=CASES, help="repeat to select cases; default all three")
    args = parser.parse_args()
    cases = list(dict.fromkeys(args.case or CASES))
    inputs = args.data or args.out/"inputs"
    final = args.out/"verification"
    if final.exists():
        parser.error(f"verification output already exists: {final}")
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.prepared:
        inputs.mkdir(parents=True, exist_ok=True)
        get_era5(inputs, cases=cases)
        get_era5(inputs, spinup=True, cases=cases)
        prepare_rain(inputs, truncation=21, cases=cases)
    # Incomplete passes leave reusable inputs and never publish a half-written case set.
    with TemporaryDirectory(dir=args.out) as staging:
        output = Path(staging)/"verification"
        output.mkdir()
        for case in cases:
            print(f"Running {case} (direct and 12h nudging)", flush=True)
            verify_case(case, inputs, output)
        output.rename(final)
    print(final, flush=True)


if __name__ == "__main__":
    main()
