"""Annual diagnostics for the multi-century experiments in tutorial sections 6.2–6.3."""

import argparse
import csv
from datetime import date
from pathlib import Path

import numpy as np

from .climate import ClimateModel, ClimateState
from .experiments import Forcing, historical_path
from .ocean import DEPTH
from .solar import ModelClock


def run_case(case, output, forcing_file, truncation=1, dt=7200, years=None, initial=None):
    duration = {"historical": 165, "one-percent": 140, "abrupt4x": 150, "control": 165}
    years = duration[case] if years is None else years
    if years < 1 or dt <= 0 or 86400 % dt:
        raise ValueError("Use positive whole years and a step that exactly divides the day")
    series = Forcing("historical", 280, ModelClock("1850-01-01").date(0), forcing_file).series
    if 1850 not in series or (case == "historical" and any(y not in series for y in range(1850, 1850+years))):
        raise ValueError("the CO2 record must cover 1850 and every requested historical year")
    base = series[1850]
    model = ClimateModel(truncation, 3, dt, start="1850-01-01", calendar="gregorian", co2=base, daily_mean=True)
    if initial is None:
        state = model.initial()
    else:
        saved_model, snap = ClimateModel.load(initial)
        if (saved_model.grid.truncation, saved_model.dt, saved_model.core.levels, saved_model.co2) != (truncation, dt, 3, base):
            raise ValueError("initial state is incompatible with this experiment")
        model = ClimateModel(truncation, 3, dt, start="1850-01-01", calendar="gregorian", co2=base,
                             daily_mean=True, surface_geopotential=saved_model.core.surface_geopotential)
        state = ClimateState(snap.atmosphere, None, snap.surface, steps=0)
    forcing = Forcing(case, base, model.clock.date(0), series)
    state.experiment = dict(name=case, series=forcing.series, origin_step=0)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    wet = ~state.surface.land_mask
    wet_area = model.grid.area_mean(wet)
    with (output / "annual.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = None
        for year in range(1850, 1850 + years):
            days = (date(year + 1, 1, 1) - date(year, 1, 1)).days
            count = int(days * 86400 / dt)
            totals = {}
            for _ in range(count):
                midpoint = model.clock.date((state.steps + 0.5) * dt)
                state, diag = model.advance(state, co2=forcing(midpoint))
                # Y_00 = 1/sqrt(2) in the model's meridional normalization.
                diag["lowest_air_temperature_K"] = state.atmosphere[model.core.t][-1, 0, 0].real / np.sqrt(2)
                ocean_column = np.sum(state.surface.ocean_temperature * DEPTH[:, None, None], axis=0) / DEPTH.sum()
                diag["ocean_temperature_K"] = model.grid.area_mean(ocean_column * wet) / wet_area
                for key, value in diag.items():
                    totals[key] = totals.get(key, 0.0) + value
            row = dict(year=year, steps=count, **{k: v / count for k, v in totals.items()})
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            temporary = output / "restart.tmp"
            model.save(temporary, state)
            temporary.replace(output / "restart.npz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=("control", "historical", "one-percent", "abrupt4x"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--forcing", default=historical_path())
    parser.add_argument("--initial", help="coupled spin-up checkpoint to rebase to 1850")
    parser.add_argument("--truncation", type=int, default=1)
    parser.add_argument("--dt", type=int, default=7200)
    parser.add_argument("--years", type=int)
    args = parser.parse_args()
    run_case(args.case, args.out, args.forcing, args.truncation, args.dt, args.years, args.initial)


if __name__ == "__main__":
    main()
