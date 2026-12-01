"""Integrate an ERA5-initialized case for ten days and verify each daily forecast."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learning_gcm.climate import ClimateModel
from learning_gcm.dynamics import SpectralGrid
from learning_gcm.experiment_data import (
    AreaRemap, CASES, SST_STORE, WB_STORE, paired_rmse, pressure_to_sigma, sigma_to_pressure,
)
from learning_gcm.surface import FRESH_FREEZE


def height_at_pressure(temperature, interfaces, ps, terrain, pressure_pa, rd, g):
    """Integrate dΦ = −Rd T d ln p with the core's layer-constant temperature."""
    interfaces = interfaces[:, None, None] * ps
    lower = np.maximum(interfaces[1:], pressure_pa)
    upper = np.maximum(interfaces[:-1], pressure_pa)
    height = (terrain + rd * np.sum(temperature * np.log(lower / upper), axis=0)) / g
    return np.where(ps >= pressure_pa, height, np.nan)


def nudged_state(model, direct, history, remap, native_sst, start):
    """Assimilate only past analyses during a 12 h spin-up, then reset the forecast clock."""
    if 3600 % model.dt or not np.array_equal(history["lead_hours"], [-12, -6]):
        raise ValueError("Nudging requires two past analyses and a step dividing each hour")
    if str(history["start_utc"]) != start:
        raise ValueError("The spin-up bundle must match the forecast issue time")
    times = [np.datetime64(start, "h") - np.timedelta64(h, "h") for h in (12, 6)]
    targets = []
    for i, time in enumerate(times):
        past = ClimateModel(model.grid.truncation, model.core.levels, model.dt, start=str(time),
                            co2=model.co2, land_fraction=model.land_fraction,
                            sea_surface_temperature=native_sst(history["sea_surface_temperature"][i]),
                            surface_geopotential=model.core.surface_geopotential)
        state = past.initial()
        ps = remap(history["surface_pressure"][i])
        variables = [remap(history[name][i]) for name in
                     ("u_component_of_wind", "v_component_of_wind", "temperature", "specific_humidity")]
        variables[-1] = np.maximum(variables[-1], 0)
        cols = [pressure_to_sigma(x, history["pressure_hpa"], ps, past.core.sigma) for x in variables]
        soil = np.where(state.surface.land_mask, remap(history["2m_temperature"][i]), state.surface.soil_temperature)
        surface = replace(state.surface, soil_temperature=soil, deep_soil_temperature=soil.copy(),
                          land_ice=np.where(state.surface.land_mask & (soil < FRESH_FREEZE), state.surface.soil_water, 0))
        targets.append(replace(state, atmosphere=past.core.from_fields(*cols, ps), surface=surface))
        if i == 0:
            spin_model = past
    targets.append(direct)
    state = targets[0]
    # First four of the tutorial's 25 levels are free. Preserve a corresponding
    # top fraction at other resolutions, retaining at least one nudged layer.
    free = min(model.core.levels - 1, max(1, round(4 * model.core.levels / 25)))
    levels = model.core.levels
    air_weight = np.full((4 * levels + 1, 1, 1), -np.expm1(-1.))
    for first in range(0, 4 * levels, levels):
        air_weight[first:first + free] = 0.
    surface_weight = -np.expm1(-1/24)
    for hour in range(1, 13):
        for _ in range(int(3600 / model.dt)):
            state, _ = spin_model.advance(state)
        left = (hour - 1) // 6
        alpha = (hour - 6 * left) / 6
        before, after = targets[left:left + 2]
        def target(a, b):
            return (1 - alpha) * a + alpha * b
        atm = state.atmosphere + air_weight * (target(before.atmosphere, after.atmosphere) - state.atmosphere)
        updated = {}
        for name in ("soil_temperature", "deep_soil_temperature", "ocean_temperature"):
            a, b, old = (getattr(s.surface, name) for s in (before, after, state))
            if name == "ocean_temperature":
                value = old.copy()
                value[0] += surface_weight * (target(a[0], b[0]) - old[0])
            else:
                value = old + surface_weight * (target(a, b) - old)
            updated[name] = value
        state = replace(state, atmosphere=atm, surface=replace(state.surface, **updated))
    return replace(state, previous=None, steps=0)


def forecast(data, truncation, levels, dt, co2, history=None, samples=None, daily_rain=None, on_daily=None):
    if dt <= 0 or 86400 % dt or levels < 2:
        raise ValueError("Use at least two levels and a positive integer time step dividing one day")
    leads = data["lead_hours"]
    if not np.array_equal(leads, np.arange(0, 241, 24)):
        raise ValueError("Expected eleven daily analyses from +0 through +240 h")
    case = str(data["case"])
    start = str(data["start_utc"])
    if CASES[case] != start:
        raise ValueError("Initial date and case name disagree")
    grid = SpectralGrid(truncation)
    remap = AreaRemap(data["latitude"], data["longitude"], grid)
    native_sst = AreaRemap(data["sst_latitude"], data["sst_longitude"], grid)
    sst = native_sst(data["sea_surface_temperature"])
    land = np.clip(remap(data["land_sea_mask"]), 0, 1)
    if not np.isfinite(sst[land < .5]).all():
        raise ValueError("Missing SST in a model ocean cell")
    terrain = remap(data["geopotential_at_surface"])
    model = ClimateModel(truncation, levels, dt, start=start, co2=co2,
                         land_fraction=land, sea_surface_temperature=sst, surface_geopotential=terrain)
    state = model.initial()
    land_mask = state.surface.land_mask
    # In the absence of soil-profile analyses, initialize both soil reservoirs
    # at observed 2 m air temperature. The subsequent land balance is prognostic.
    soil = np.where(land_mask, remap(data["2m_temperature"]), state.surface.soil_temperature)
    surface = replace(state.surface, soil_temperature=soil, deep_soil_temperature=soil.copy(),
                      land_ice=np.where(land_mask & (soil < FRESH_FREEZE), state.surface.soil_water, 0.0))
    native_ps = data["surface_pressure"]
    ps = remap(native_ps)
    pressure = data["pressure_hpa"]
    native_temp = data["temperature"]
    native_wind = data["u_component_of_wind"]
    native_v = data["v_component_of_wind"]
    native_q = data["specific_humidity"]
    inputs = (remap(native_wind[0]), remap(native_v[0]), remap(native_temp[0]),
              np.maximum(remap(native_q[0]), 0))
    sigma = model.core.sigma
    atmospheric = [pressure_to_sigma(x, pressure, ps[0], sigma) for x in inputs]
    state = replace(state, atmosphere=model.core.from_fields(*atmospheric, ps[0]), surface=surface)
    if history is not None:
        coords = ("pressure_hpa", "latitude", "longitude", "sst_latitude", "sst_longitude")
        if any(not np.array_equal(history[key], data[key]) for key in coords):
            raise ValueError("Spin-up and forecast coordinates differ")
        state = nudged_state(model, state, history, remap, native_sst, start)
    def at(p):
        return np.flatnonzero(pressure == p).item()
    def above_ground(native, hpa):
        return remap(np.where(native_ps >= hpa * 100, native, np.nan))
    observed = {"T500_K": above_ground(native_temp[:, at(500)], 500),
                "T850_K": above_ground(native_temp[:, at(850)], 850),
                "U850_m_s": above_ground(native_wind[:, at(850)], 850),
                "V850_m_s": above_ground(native_v[:, at(850)], 850),
                "Q700_g_kg": 1000 * above_ground(native_q[:, at(700)], 700),
                "surface_pressure_Pa": ps,
                "Z500_m": above_ground(data["geopotential_500"], 500) / model.core.gravity}
    observed["wind850_m_s"] = np.stack((observed["U850_m_s"], observed["V850_m_s"]), axis=1)
    pressure_pa = {"T500_K": 50000, "T850_K": 85000, "U850_m_s": 85000, "V850_m_s": 85000,
                   "wind850_m_s": 85000, "Q700_g_kg": 70000, "surface_pressure_Pa": 0, "Z500_m": 50000}
    terrain = grid.synthesize(grid.analyze(terrain))
    rows = []
    for i, lead in enumerate(leads):
        if i:
            if daily_rain is not None:
                rain = np.zeros(model.core.grid_shape)
            for _ in range(86400 // dt):
                state, diagnostics = model.advance(state, grid_precipitation=daily_rain is not None)
                if daily_rain is not None:
                    rain += diagnostics["precipitation_kg_m2_s"] * dt
            if daily_rain is not None:
                daily_rain.append(rain)
        f = model.core.fields(state.atmosphere)
        if on_daily is not None:
            on_daily(int(lead), model, state, f)
        mps = f["surface_pressure"]
        predicted = {name: sigma_to_pressure(f[field], sigma, mps, p)
                     for name, field, p in (("T500_K", "temperature", 50000),
                                            ("T850_K", "temperature", 85000),
                                            ("U850_m_s", "u", 85000), ("V850_m_s", "v", 85000))}
        predicted["wind850_m_s"] = np.stack((predicted["U850_m_s"], predicted["V850_m_s"]))
        predicted["Q700_g_kg"] = 1000 * sigma_to_pressure(f["humidity"], sigma, mps, 70000)
        predicted["surface_pressure_Pa"] = mps
        predicted["Z500_m"] = height_at_pressure(f["temperature"], model.core.interfaces, mps,
                                                 terrain, 50000, model.core.rd, model.core.gravity)
        entry = {"lead_hours": int(lead), "valid_utc": str(np.datetime64(start, "h") + np.timedelta64(int(lead), "h"))}
        fields_for_pair = {}
        for name, analysis in observed.items():
            p = pressure_pa[name]
            mask = (ps[i] >= p) & (ps[0] >= p) & (mps >= p)
            entry[name] = paired_rmse(predicted[name], analysis[i], analysis[0], grid.weights, mask)
            if samples is not None:
                fields_for_pair[name] = (predicted[name], analysis[i], analysis[0], mask)
        if samples is not None:
            samples.append(fields_for_pair)
        rows.append(entry)
    return {"case": case, "initialization": "direct" if history is None else "12h_nudging",
            "weatherbench2_store": WB_STORE, "sst_store": SST_STORE,
            "parameters": model.parameters(), "grid": [grid.nlat, grid.nlon],
            "daily_verification": rows}


def common_scores(direct, nudged, direct_samples, nudged_samples, weights):
    """Apply the intersection of direct, nudged, and analysis masks at each valid time."""
    for i, (d, n) in enumerate(zip(direct_samples, nudged_samples, strict=True)):
        for name, (f, target, baseline, mask) in d.items():
            nf, _, _, nmask = n[name]
            finite = np.isfinite(f) & np.isfinite(nf)
            valid = mask & nmask & (np.all(finite, axis=0) if finite.ndim == 3 else finite)
            direct["daily_verification"][i][name] = paired_rmse(f, target, baseline, weights, valid)
            nudged["daily_verification"][i][name] = paired_rmse(nf, target, baseline, weights, valid)
    for result in (direct, nudged):
        result["verification_mask"] = "intersection_of_direct_nudged_and_analyses"


def save_forecast(result, source, spinup, out):
    result["input_npz_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    prefix = "forecast"
    if result["initialization"] == "12h_nudging":
        result["spinup_npz_sha256"] = hashlib.sha256(spinup.read_bytes()).hexdigest()
        prefix = "forecast-nudged"
    destination = out / f"{prefix}-{result['case']}.json"
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="directory from prepare_experiment_data.py era5")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", action="append", choices=CASES, help="repeat to select cases; default is all three")
    parser.add_argument("--truncation", type=int, default=21)
    parser.add_argument("--levels", type=int, default=8)
    parser.add_argument("--dt", type=int, default=1200)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--nudged", action="store_true", help="run only the 12 h nudged initial condition")
    mode.add_argument("--compare", action="store_true", help="run direct and nudged and score on their shared valid grid")
    parser.add_argument("--co2", type=float, default=414.0, help="fixed CO2 concentration, ppm")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for case in args.case or CASES:
        source = args.data / f"{case}.npz"
        spinup = args.data / f"{case}-spinup.npz"
        with ExitStack() as stack:
            data = stack.enter_context(np.load(source, allow_pickle=False))
            history = stack.enter_context(np.load(spinup, allow_pickle=False)) if args.nudged or args.compare else None
            params = data, args.truncation, args.levels, args.dt, args.co2
            if args.compare:
                d, n = [], []
                direct = forecast(*params, samples=d)
                nudged = forecast(*params, history=history, samples=n)
                common_scores(direct, nudged, d, n, SpectralGrid(args.truncation).weights)
                results = [direct, nudged]
            else:
                results = [forecast(*params, history=history)]
        for result in results:
            destination = save_forecast(result, source, spinup, args.out)
            print(f"{case} +240 h: {destination}", flush=True)


if __name__ == "__main__":
    main()
