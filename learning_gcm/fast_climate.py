"""Compiled, fixed-step small-grid integration of the split coupled GCM.

Install the optional Numba dependency for multi-century T1/T2 runs. Each
January-to-January call uses the ordinary calendar, solar geometry, CO2
forcing and cold-start routines. Only the time stepping is JIT-compiled.
"""

import argparse
import calendar
import csv
import json
from pathlib import Path
from time import perf_counter
from hashlib import sha256
from platform import python_version

import numpy as np
from numba import njit
from numba import __version__ as numba_version

from .climate import ClimateModel, ClimateState
from .experiments import Forcing, historical_path
from .fast_primitive import apply_physics, dry_step, prepare
from .fast_surface import LAND, SOIL, TEMP, column, pack_surface, sum_layer, surface_geometry, surface_step, unpack_surface
from .solar import ModelClock, insolation


COLUMNS = ("co2_ppm", "surface_temperature_K", "toa_net_W_m2", "precipitation_mm_day",
           "evaporation_mm_day", "lowest_air_temperature_K", "ocean_temperature_K")
DURATION = {"control": 165, "historical": 165, "one-percent": 140, "abrupt4x": 150}


@njit(cache=True)
def integrate(atmos, surface, c, edges, geo, neighbours, sunlight, ppm, dt):
    values = np.zeros(7)
    levels = len(c.ds)
    air_sum = np.zeros_like(atmos[2*levels:3*levels])
    grid_sum = np.zeros((6, surface.shape[1]))
    globe = geo[0].sum()
    wet = np.sum(geo[0] * (1.0 - surface[LAND]))
    if wet <= 0:
        raise ValueError("the coupled long-run experiment requires ocean cells")
    for i in range(len(ppm)):
        dry, u, v, t, q, ps = dry_step(atmos, c, dt)
        du, dv, delta_t, delta_q, flux = column(t, q, u, v, ps, edges, surface, sunlight[i], ppm[i], dt)
        atmos = apply_physics(dry, du, dv, delta_t, delta_q, c)
        surface = surface_step(surface, flux, geo, neighbours, dt)
        air_sum += atmos[2*levels:3*levels]
        skin, top, precip, evapor, ocean = 0.0, 0.0, 0.0, 0.0, 0.0
        for j in range(surface.shape[1]):
            area = geo[0, j]
            if surface[LAND, j] == 0:
                ocean += area * sum_layer(surface, TEMP, j)
                skin += area * surface[TEMP, j]
                grid_sum[0, j] += surface[TEMP, j]
            else:
                skin += area * surface[SOIL, j]
                grid_sum[0, j] += surface[SOIL, j]
            for k in range(3):
                grid_sum[1+k, j] += surface[TEMP+k, j]
            grid_sum[4, j] += flux[5, j]
            grid_sum[5, j] += flux[1, j] * 86400
            top += area * flux[5, j]
            precip += area * flux[1, j]
            evapor += area * flux[2, j]
        values[0] += ppm[i]
        values[1] += skin / globe
        values[2] += top / globe
        values[3] += 86400 * precip / globe
        values[4] += 86400 * evapor / globe
        values[5] += atmos[3 * len(c.ds) - 1, 0, 0].real / np.sqrt(2)
        values[6] += ocean / wet
    if not np.isfinite(values).all() or not np.isfinite(surface).all():
        raise FloatingPointError("nonfinite state in long integration")
    return atmos, surface, values / len(ppm), air_sum / len(ppm), grid_sum / len(ppm)


def solar_year(model, leap):
    clock = ModelClock("2000-01-01" if leap else "2001-01-01")
    count = int((365 + leap) * 86400 / model.dt)
    midpoints = (np.arange(count) + 0.5) * model.dt
    return np.stack([insolation(model.grid.latitude, model.grid.longitude, clock.date(sec), daily_mean=True).ravel()
                     for sec in midpoints])


def target_forcing(case, year, count, base, series):
    if case == "one-percent":
        elapsed = year - 1850 + (np.arange(count) + 0.5) / count
        return base * 1.01**elapsed
    value = series[year] if case == "historical" else base * (4 if case == "abrupt4x" else 1)
    return np.full(count, value, dtype=float)


def read_co2(path):
    return Forcing("historical", 280, ModelClock("1850-01-01").date(0), path).series


def run(case, output, co2_file, *, truncation=1, dt=7200, spinup=None, member="warm", years=None):
    if dt <= 0 or 86400 % dt != 0:
        raise ValueError("dt must be positive and divide the day exactly")
    if years is not None and years < 1:
        raise ValueError("years must be positive")
    spin = case == "spinup"
    if spin:
        # Sample year N through N+9 after the cold start.
        count = (500 if years is None else years) + 9
        start = 1850 - count
    else:
        if spinup is None:
            raise ValueError("experiment branches require a shared spin-up directory")
        count = DURATION[case] if years is None else years
        start = 1850
    series = read_co2(co2_file)
    if 1850 not in series or (case == "historical" and any(y not in series for y in range(start, start+count))):
        raise ValueError("the CO2 record must cover 1850 and every requested historical year")
    base = series[1850]
    model = ClimateModel(truncation, 3, dt, start=f"{start}-01-01", co2=base, daily_mean=True)
    if spin:
        state = model.initial()
    else:
        old, state = ClimateModel.load(Path(spinup) / (member + ".npz"))
        if (old.grid.truncation, old.core.levels, old.dt, old.co2) != (truncation, 3, dt, base):
            raise ValueError("selected branch parameters differ from the spin-up")
        model = ClimateModel(truncation, 3, dt, start=f"{start}-01-01", co2=base, daily_mean=True,
                             surface_geopotential=old.core.surface_geopotential)
        state = ClimateState(state.atmosphere, None, state.surface, steps=0)
    atm, surface = state.atmosphere, pack_surface(state.surface)
    c = prepare(model.core, dt)
    geo, neighbours = surface_geometry(model.grid)
    suns = {leap: solar_year(model, leap) for leap in (False, True)}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    meta = dict(case=case, member=None if spin else member, start=start, years=count,
                parameters=model.parameters(), grid_shape=model.core.grid_shape,
                python=python_version(), numpy=np.__version__, numba=numba_version,
                forcing_sha256=sha256(Path(co2_file).read_bytes()).hexdigest(),
                initial_checkpoint_sha256=None if spin else sha256((Path(spinup)/(member+".npz")).read_bytes()).hexdigest())
    extrema = {}
    maps = {}
    elapsed_steps = 0
    start_time = perf_counter()
    with (output / "annual.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("year", "steps", *COLUMNS))
        for year in range(start, start + count):
            sun = suns[calendar.isleap(year)]
            ppms = target_forcing(case, year, len(sun), base, series)
            atm, surface, values, air, grid_mean = integrate(atm, surface, c, model.core.interfaces, geo, neighbours, sun, ppms, dt)
            if not spin:
                for first, last in ((1855, 1859), (1910, 1929), (1980, 1989), (1990, 1999), (2005, 2014)):
                    if start <= first <= year <= last < start + count:
                        # Equal weight per year, consistent with annual-anomaly diagnostics.
                        period = f"{first}_{last}"
                        spatial = np.concatenate((model.core._synthesize(air),
                                                  grid_mean.reshape((-1, *model.core.grid_shape))))
                        maps[period] = maps.get(period, 0.0) + spatial / (last - first + 1)
            elapsed_steps += len(sun)
            writer.writerow((year, len(sun), *values))
            stream.flush()
            selection = []
            if spin and year >= start + count - 10:
                metric = float(values[COLUMNS.index("lowest_air_temperature_K")])
                for key, sign in (("warm", 1), ("cold", -1)):
                    if key not in extrema or sign * metric > sign * extrema[key]["temperature_K"]:
                        extrema[key] = dict(year=year, model_year=year-start+1, temperature_K=metric)
                        selection.append(key)
            if (year - start + 1) % 25 == 0 or year == start + count - 1 or selection:
                provenance = dict(name="control" if spin else case, origin_step=0,
                                  series=series if case == "historical" else {})
                checkpoint = ClimateState(atm, None, unpack_surface(surface, model.grid), elapsed_steps, provenance)
                for name in ["restart", *selection]:
                    temporary = output / (name + ".tmp")
                    model.save(temporary, checkpoint)
                    temporary.replace(output / (name + ".npz"))
    meta.update(end_year=start+count-1, steps=elapsed_steps, extrema=extrema, duration_seconds=perf_counter()-start_time)
    if maps:
        np.savez_compressed(output / "period-means.npz", latitude_deg=np.rad2deg(model.grid.latitude),
                            longitude_deg=np.rad2deg(model.grid.longitude), sigma=model.core.sigma,
                            land_mask=state.surface.land_mask,
                            fields=np.array(["air_top_K", "air_mid_K", "air_bottom_K", "skin_K", "ocean_top_K",
                                             "ocean_mid_K", "ocean_bottom_K", "toa_W_m2", "rain_mm_day"]), **maps)
    (output / "summary.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=("suite", "spinup", *DURATION))
    parser.add_argument("--out", required=True)
    parser.add_argument("--forcing", default=historical_path())
    parser.add_argument("--truncation", type=int, choices=(1, 2), default=1)
    parser.add_argument("--dt", type=int, default=7200)
    parser.add_argument("--spinup")
    parser.add_argument("--member", choices=("warm", "cold"), default="warm")
    parser.add_argument("--years", type=int)
    parser.add_argument("--workers", type=int, default=1, help="simultaneous branches when running a suite")
    args = parser.parse_args()
    if args.case == "suite":
        if args.years is not None or args.workers < 1:
            parser.error("the suite uses the published experiment durations and needs at least one worker")
        suite = Path(args.out)
        suite.mkdir(parents=True, exist_ok=False)
        spin = Path(args.spinup) if args.spinup else suite / "spinup"
        if args.spinup is None:
            run("spinup", spin, args.forcing, truncation=args.truncation, dt=args.dt)
        jobs = [(case, "warm", case) for case in DURATION]
        jobs.extend([(case, "cold", case + "-cold") for case in ("control", "historical")])
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            results = [pool.submit(run, case, suite / name, args.forcing, truncation=args.truncation,
                                   dt=args.dt, spinup=spin, member=member) for case, member, name in jobs]
            for result in results:
                print(json.dumps(result.result()), flush=True)
        from .long_diagnostics import collect
        collect(suite, spin, suite / "results")
        return
    print(json.dumps(run(args.case, args.out, args.forcing, truncation=args.truncation, dt=args.dt,
                         spinup=args.spinup, member=args.member, years=args.years), indent=2))


if __name__ == "__main__":
    main()
