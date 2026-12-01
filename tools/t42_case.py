"""Audit the eight T42 surface boundaries and take coupled cold-start steps."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learning_gcm.climate import ClimateModel
from learning_gcm.dynamics import SpectralGrid
from learning_gcm.surface import FRESH_FREEZE


def run(data, month, levels, dt, steps):
    grid = SpectralGrid(42)
    lat = data["latitude"]
    order = np.argsort(lat)
    if not (np.allclose(np.rad2deg(grid.latitude), lat[order]) and
            np.allclose(np.rad2deg(grid.longitude), data["longitude"])):
        raise ValueError("Boundary coordinates disagree with the T42 Gaussian grid")
    if not 1 <= month <= 12 or steps < 1:
        raise ValueError("Month must be 1..12 and steps must be positive")
    fields, audit = {}, {}
    for name in ("orography", "land_sea_mask", "surface_temperature", "sea_ice_cover",
                 "roughness_length", "background_albedo", "glacier_fraction", "soil_water_capacity"):
        array = data[name]
        slot = month if len(array) == 14 else 0
        if len(array) == 14 and not (np.array_equal(array[0], array[12])
                                     and np.array_equal(array[13], array[1])):
            raise ValueError(f"Climatological wraparound is inconsistent for {name}")
        fields[name] = array[slot][order]
        audit[name] = {"records": len(array), "selected_slot": slot, "minimum": float(array.min()),
                       "maximum": float(array.max()), "selected_area_mean": float(grid.area_mean(fields[name]))}
    temperature = fields["surface_temperature"]
    model = ClimateModel(42, levels, dt, start=f"2000-{month:02d}-01",
                         surface_geopotential=fields["orography"], land_fraction=fields["land_sea_mask"],
                         sea_surface_temperature=temperature)
    state = model.initial()
    s = state.surface
    soil = np.where(s.land_mask, temperature, s.soil_temperature)
    ice = np.where(s.land_mask, 0, 200 * np.clip(fields["sea_ice_cover"] / 100, 0, 1))
    surface = replace(s, soil_temperature=soil, deep_soil_temperature=soil.copy(), sea_ice=ice,
                      land_ice=np.where(s.land_mask & (soil < FRESH_FREEZE), s.soil_water, 0))
    state = replace(state, surface=surface)
    for _ in range(steps):
        state, diag = model.advance(state)
    return {"grid": [grid.nlat, grid.nlon], "parameters": model.parameters(), "surface_fields": audit,
            "steps": steps, "elapsed_seconds": steps * dt, "last_step": diag}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="prepared t42-surface.npz")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--month", type=int, default=1)
    parser.add_argument("--levels", type=int, default=3)
    parser.add_argument("--dt", type=int, default=120)
    parser.add_argument("--steps", type=int, default=4)
    args = parser.parse_args()
    with np.load(args.data, allow_pickle=False) as data:
        result = run(data, args.month, args.levels, args.dt, args.steps)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"T42: {result['elapsed_seconds']} simulated seconds, {args.out}")


if __name__ == "__main__":
    main()
