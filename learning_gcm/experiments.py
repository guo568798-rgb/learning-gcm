"""Run reproducible coupled control and CO2 experiments with calendar-aware forcing."""
import argparse
import csv
from dataclasses import fields
import json
from pathlib import Path
from sysconfig import get_path
from time import perf_counter

import numpy as np

from .climate import ClimateModel
from .surface import surface_temperature


def historical_path():
    source = Path(__file__).resolve().parents[1] / "data" / "historical-co2.csv"
    if source.is_file():
        return source
    return Path(get_path("data")) / "share" / "learning-gcm" / "historical-co2.csv"


def year_fraction(date):
    return date.year + (date.day_of_year - 1 + date.seconds_of_day / 86400) / date.days_in_year


class Forcing:
    def __init__(self, name, base, origin, historical=None, *, origin_step=0):
        self.name, self.base, self.origin = name, base, year_fraction(origin)
        self.origin_step = origin_step
        if name not in ("control", "historical", "one-percent", "abrupt4x"):
            raise ValueError("unknown forcing")
        self.series = {}
        if name == "historical":
            if historical is None:
                raise ValueError("historical runs require a CSV with year,co2_ppm columns")
            if isinstance(historical, dict):
                pairs = historical.items()
            else:
                with Path(historical).open(encoding="utf-8", newline="") as stream:
                    pairs = [(row["year"], row["co2_ppm"]) for row in csv.DictReader(stream)]
            for year, value in pairs:
                y, ppm = int(year), float(value)
                if y in self.series or not np.isfinite(ppm) or ppm <= 0:
                    raise ValueError("invalid annual CO2 series")
                self.series[y] = ppm

    def __call__(self, date):
        if self.name == "historical":
            if date.year not in self.series:
                raise ValueError(f"missing historical CO2 for {date.year}")
            return self.series[date.year]
        if self.name == "one-percent":
            return self.base * 1.01 ** (year_fraction(date) - self.origin)
        return self.base * (4 if self.name == "abrupt4x" else 1)


def run(model, state, forcing, count, out, sample_seconds=86400):
    if count < 1 or not np.isfinite(sample_seconds) or sample_seconds <= 0:
        raise ValueError("run length and diagnostic interval must be positive")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    start_step = state.steps
    state.experiment = dict(name=forcing.name, series=forcing.series, origin_step=forcing.origin_step)
    start_date = model.clock.date(start_step * model.dt)
    start_wall = perf_counter()
    # Each record contains means from advance() and end-of-interval core diagnostics.
    rows = 0
    bucket = {}
    first_step = state.steps
    with (out / "diagnostics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = None
        for i in range(count):
            midpoint = model.clock.date((state.steps + 0.5) * model.dt)
            state, diag = model.advance(state, co2=forcing(midpoint))
            for name, val in diag.items():
                bucket[name] = bucket.get(name, 0.0) + val
            seconds = state.steps * model.dt
            end_date = model.clock.date(seconds)
            crossed = int(seconds / sample_seconds) != int((state.steps-1)*model.dt / sample_seconds)
            if crossed or i + 1 == count:
                size = state.steps - first_step
                record = dict(date=end_date.isoformat(), step=state.steps, mean_over_steps=size)
                record.update({k: v/size for k, v in bucket.items()})
                record.update(model.core.diagnostics(state.atmosphere))
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=record)
                    writer.writeheader()
                writer.writerow(record)
                rows += 1
                bucket.clear()
                first_step = state.steps
            if end_date.year != midpoint.year or (i + 1) % 4096 == 0:
                stream.flush()
                model.save(out / "restart.npz", state)
        model.save(out / "restart.npz", state)
    grid = model.core.fields(state.atmosphere)
    np.savez_compressed(out / "fields.npz", latitude_deg=np.rad2deg(model.grid.latitude),
                        longitude_deg=np.rad2deg(model.grid.longitude), sigma=model.core.sigma,
                        skin_temperature_K=surface_temperature(state.surface), **grid)
    summary = dict(case=forcing.name, parameters=model.parameters(), start_date=start_date.isoformat(),
                   end_date=end_date.isoformat(), first_step=start_step, steps=count, rows=rows,
                   elapsed_seconds=perf_counter()-start_wall, last_interval=record)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return summary


def benchmark(truncations=(3, 5, 10), levels=3, steps=24):
    if steps < 1:
        raise ValueError("benchmark steps must be positive")
    result = []
    for truncation in truncations:
        model = ClimateModel(truncation, levels)
        state, _ = model.advance(model.initial())
        samples = []
        for _ in range(steps):
            begin = perf_counter()
            state, _ = model.advance(state)
            samples.append(perf_counter()-begin)
        size = state.atmosphere.nbytes + sum(getattr(state.surface, f.name).nbytes for f in fields(state.surface))
        result.append(dict(truncation=truncation, levels=levels, steps=steps, dt=model.dt,
                           prognostic_bytes=size, median_seconds_per_step=float(np.median(samples)),
                           grid_shape=model.core.grid_shape))
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    bench = commands.add_parser("benchmark")
    bench.add_argument("--steps", type=int, default=24)
    r = commands.add_parser("run")
    r.add_argument("--case", choices=["control", "historical", "one-percent", "abrupt4x"])
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--restart", type=Path)
    r.add_argument("--forcing", type=Path)
    r.add_argument("--start")
    r.add_argument("--calendar", choices=["gregorian","360_day"])
    r.add_argument("--daily-mean", action="store_true", default=None)
    r.add_argument("--co2", type=float)
    r.add_argument("--truncation", type=int)
    r.add_argument("--levels", type=int)
    r.add_argument("--dt", type=float)
    r.add_argument("--sample-days", type=float, default=1)
    lengths = r.add_mutually_exclusive_group()
    lengths.add_argument("--days", type=float)
    lengths.add_argument("--until", help="exclusive end on January 1 of this year", type=int)
    a = p.parse_args(argv)
    if a.command == "benchmark":
        print(json.dumps(benchmark(steps=a.steps), indent=2))
        return
    keys = ("truncation", "levels", "dt", "co2", "daily_mean", "start", "calendar")
    options = {key: getattr(a, key) for key in keys if getattr(a, key) is not None}
    if a.restart:
        model, state = ClimateModel.load(a.restart)
        saved = model.parameters()
        for key, value in options.items():
            if value != saved[key]:
                p.error(f"--{key.replace('_','-')} conflicts with the saved value {saved[key]}")
    else:
        options.setdefault("start", "1850-01-01")
        model = ClimateModel(**options)
        state = model.initial()
    if a.until is not None:
        end = model.clock.date(0)
        if model.clock.calendar == "gregorian":
            from datetime import datetime
            stop = (datetime(a.until, 1, 1) - model.clock.epoch).total_seconds()
        else:
            stop = ((a.until - end.year)*360 - end.day_of_year + 1)*86400 - end.seconds_of_day
        seconds = stop - state.steps * model.dt
    else:
        seconds = (a.days if a.days is not None else 10)*86400
    if not np.isfinite(seconds):
        p.error("duration must be finite")
    count = round(seconds / model.dt)
    if count < 1 or not np.isclose(count*model.dt, seconds, atol=1e-5, rtol=0):
        p.error("duration must be a positive whole number of model steps")
    stored = state.experiment or {}
    case = a.case or stored.get("name", "control")
    series = a.forcing or stored.get("series") or historical_path()
    origin_step = stored.get("origin_step", 0) if case == stored.get("name") else state.steps
    forcing = Forcing(case, model.co2, model.clock.date(origin_step * model.dt), series,
                      origin_step=origin_step)
    if case == "historical":
        first = model.clock.date((state.steps + .5)*model.dt)
        last = model.clock.date((state.steps + count - .5)*model.dt)
        missing = set(range(first.year, last.year+1)) - forcing.series.keys()
        if missing:
            p.error(f"historical CO2 missing for year {min(missing)}")
    print(json.dumps(run(model, state, forcing, count, a.out, a.sample_days*86400), indent=2))


if __name__ == "__main__":
    main()

