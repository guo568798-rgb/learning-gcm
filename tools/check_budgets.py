"""Audit whole-model water and energy inventories against surface exchange and TOA radiation."""

import argparse
import json

import numpy as np

from learning_gcm.climate import ClimateModel
from learning_gcm.ocean import CP, DEPTH, RHO, density_anomaly
from learning_gcm.physics import LV
from learning_gcm.surface import DEEP_CAPACITY, FRESH_FREEZE, LATENT_FUSION, SOIL_CAPACITY


def inventories(model, state):
    """Global-area means of stores in kg/m² (water) or J/m² (energy)."""
    core = model.core
    atmosphere = core.fields(state.atmosphere)
    surface = state.surface
    mass = atmosphere["surface_pressure"] * core.ds[:, None, None] / core.gravity
    water = np.sum(mass * atmosphere["humidity"], axis=0)
    air_kinetic = 0.5*(atmosphere["u"]**2 + atmosphere["v"]**2)
    air_energy = np.sum(mass*(core.cp*(atmosphere["temperature"]-FRESH_FREEZE) +
                              air_kinetic + core.surface_geopotential), axis=0) + LV*water
    h = DEPTH[:, None, None]
    depth_mid = -(np.cumsum(h, axis=0) - 0.5*h)
    ocean_mass = RHO*h
    zero = 0.0
    land, wet = surface.land_mask, ~surface.land_mask
    virtual_water = np.sum(ocean_mass*(35-surface.salinity)/35, axis=0)
    mean = model.grid.area_mean
    water_stores = {
        "air_vapour": mean(water),
        "land_liquid_and_ice": mean(np.where(land, surface.soil_water, zero)),
        "sea_ice": mean(np.where(wet, surface.sea_ice, zero)),
        "ocean_virtual_freshwater": mean(np.where(wet, virtual_water, zero)),
    }
    soil_heat = (SOIL_CAPACITY*(surface.soil_temperature-FRESH_FREEZE)
                 + DEEP_CAPACITY*(surface.deep_soil_temperature-FRESH_FREEZE))
    ocean_heat = np.sum(ocean_mass*CP*(surface.ocean_temperature-FRESH_FREEZE), axis=0)
    ocean_kinetic = np.sum(ocean_mass*0.5*(surface.east_current**2+surface.north_current**2), axis=0)
    anomaly = density_anomaly(surface.ocean_temperature, surface.salinity)
    ocean_potential = np.sum(ocean_mass*core.gravity*depth_mid*anomaly, axis=0)
    energy_stores = {
        "air_hydrostatic_kinetic_and_vapour": mean(air_energy),
        "soil_sensible": mean(np.where(land, soil_heat, zero)),
        "land_ice_latent": mean(np.where(land, -LATENT_FUSION*surface.land_ice, zero)),
        "ocean_sensible": mean(np.where(wet, ocean_heat, zero)),
        "sea_ice_latent": mean(np.where(wet, -LATENT_FUSION*surface.sea_ice, zero)),
        "ocean_kinetic": mean(np.where(wet, ocean_kinetic, zero)),
        "ocean_density_potential_anomaly": mean(np.where(wet, ocean_potential, zero)),
    }
    return water_stores, energy_stores


def check(truncation, levels, dt, days, scheme):
    duration = days*86400
    if (min(truncation, levels, days, dt) <= 0 or not np.isfinite(dt)
            or not np.isclose(duration/dt, round(duration/dt), rtol=0, atol=1e-10)):
        raise ValueError("dimensions and duration must be positive, with a whole number of steps")
    model = ClimateModel(truncation=truncation, levels=levels, dt=dt, daily_mean=True,
                         co2=280, start="2000-01-01", scheme=scheme)
    state = model.initial()
    initial_water, initial_energy = inventories(model, state)
    integrated_toa, atmospheric_source = 0.0, 0.0
    for _ in range(round(duration/dt)):
        state, flux = model.advance(state)
        integrated_toa += dt*flux["toa_net_W_m2"]
        atmospheric_source += dt/86400*(flux["evaporation_mm_day"]-flux["precipitation_mm_day"])
    final_water, final_energy = inventories(model, state)
    water = {k: final_water[k]-initial_water[k] for k in initial_water}
    energy = {k: final_energy[k]-initial_energy[k] for k in initial_energy}
    mechanical = energy["ocean_kinetic"] + energy["ocean_density_potential_anomaly"]
    return {
        "truncation": truncation, "levels": levels, "dt_s": dt, "days": days, "scheme": scheme,
        "steps": state.steps, "water_store_changes_kg_m2": water,
        "summed_water_change_kg_m2": sum(water.values()),
        "integrated_evaporation_minus_precipitation_kg_m2": atmospheric_source,
        "air_water_residual_kg_m2": water["air_vapour"]-atmospheric_source,
        "energy_store_changes_J_m2": energy, "net_TOA_J_m2": integrated_toa,
        "mean_net_TOA_W_m2": integrated_toa/duration,
        "energy_residual_without_ocean_mechanics_W_m2": (sum(energy.values())-mechanical-integrated_toa)/duration,
        "energy_residual_W_m2": (sum(energy.values())-integrated_toa)/duration,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--truncations", type=int, nargs="+", default=[3, 5])
    p.add_argument("--levels", type=int, default=3)
    p.add_argument("--dt", type=float, default=1800)
    p.add_argument("--days", type=int, default=5)
    p.add_argument("--scheme", choices=["split", "leapfrog"], default="split")
    a = p.parse_args()
    try:
        data = [check(t, a.levels, a.dt, a.days, a.scheme) for t in a.truncations]
    except ValueError as exc:
        p.error(str(exc))
    print(json.dumps(data, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
