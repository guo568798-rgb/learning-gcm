"""Independent land, thermodynamic ice and slab/deep-ocean coupling."""

from dataclasses import dataclass

import numpy as np

from .ocean import CP, DEPTH, RHO, advance_ocean


OCEAN_FREEZE = 271.35
FRESH_FREEZE = 273.15
LATENT_FUSION = 3.34e5  # J/kg
SOIL_CAPACITY = 2e6    # J/m²/K
DEEP_CAPACITY = 1.2e7
BUCKET_CAPACITY = 150.0  # kg/m², liquid portion


@dataclass
class SurfaceState:
    land_mask: np.ndarray
    soil_temperature: np.ndarray
    deep_soil_temperature: np.ndarray
    soil_water: np.ndarray       # total liquid + frozen kg/m²
    land_ice: np.ndarray         # frozen component of soil water, kg/m²
    sea_ice: np.ndarray          # kg/m²
    runoff: np.ndarray           # cumulative drainage, kg/m² of land
    ocean_temperature: np.ndarray
    salinity: np.ndarray         # g/kg
    east_current: np.ndarray
    north_current: np.ndarray


@dataclass
class SurfaceFluxes:
    """Surface heat points down; water fluxes are separate positive directions."""
    surface_heat: np.ndarray       # W/m² (radiation - sensible - latent)
    precipitation: np.ndarray      # kg/m²/s downward
    evaporation: np.ndarray        # kg/m²/s upward, negative for dew
    east_stress: np.ndarray        # Pa, applied to surface
    north_stress: np.ndarray
    toa_net: np.ndarray            # W/m², net radiation into the full column


def initialize_surface(grid, land_mask=None, sea_surface_temperature=None):
    """Start with idealized continents, or a caller-supplied wet/dry map and SST (K)."""
    lat = grid.latitude[:, None]
    lon = grid.longitude[None, :]
    shape = (grid.nlat, grid.nlon)
    default_land = (np.cos(lat) * (np.cos(2 * lon + lat) + 0.4 * np.sin(3 * lon - lat)) > 0.38)
    supplied = default_land if land_mask is None else np.asarray(land_mask)
    if supplied.shape != shape or not np.all((supplied == 0) | (supplied == 1)):
        raise ValueError("land_mask must be a binary array on the model grid")
    land = supplied.astype(bool, copy=True)
    climate = np.broadcast_to(300.0 - 30 * np.sin(lat)**2, shape)
    sst = climate if sea_surface_temperature is None else np.asarray(sea_surface_temperature, dtype=float)
    if sst.shape != shape or not np.isfinite(sst[~land]).all():
        raise ValueError("SST must be in kelvin and finite at every ocean point")
    if np.any((sst[~land] < 240) | (sst[~land] > 345)):
        raise ValueError("SST is outside the supported initial range [240,345] K")
    sst = np.where(land, climate, sst)
    top = np.maximum(sst, OCEAN_FREEZE)
    t = np.stack((top, 0.5 * (top + 277.0), np.minimum(top, 277.0)))
    soil = climate - 2.0
    zeros = np.zeros(shape)
    sea_ice = np.where(land, 0, np.maximum(0, OCEAN_FREEZE - sst) * 100.0)
    return SurfaceState(land, soil.copy(), soil.copy(), np.where(land, 75.0, 0),
                        np.where(land & (soil < FRESH_FREEZE), 75.0, 0),
                        sea_ice, zeros, t, np.full_like(t, 35.0), np.zeros_like(t), np.zeros_like(t))


def surface_temperature(state):
    return np.where(state.land_mask, state.soil_temperature, state.ocean_temperature[0])


def surface_albedo(state):
    sea_cover = np.clip(state.sea_ice / 200.0, 0, 1)
    frozen_land = np.clip(state.land_ice / 12.0, 0, 1)
    return np.where(state.land_mask, 0.22 + 0.40 * frozen_land, 0.07 + 0.53 * sea_cover)


def step_surface(grid, state, fluxes, dt):
    """Apply one atmospheric forcing interval to a new surface state."""
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Coupling interval must be positive seconds")
    land = state.land_mask
    wet = ~land
    if any(np.shape(value) != land.shape or not np.isfinite(value).all() for value in vars(fluxes).values()):
        raise ValueError("Every surface flux must be a finite field on the model grid")
    if np.any(fluxes.precipitation < 0):
        raise ValueError("Precipitation must be nonnegative")
    net_fresh = dt * (fluxes.precipitation - fluxes.evaporation)

    # Relax the two soil reservoirs with exactly equal and opposite conductive fluxes.
    inverse_capacity = 1 / SOIL_CAPACITY + 1 / DEEP_CAPACITY
    exchanged = ((state.soil_temperature - state.deep_soil_temperature)
                 * -np.expm1(-5.0 * inverse_capacity * dt) / inverse_capacity)
    deep = np.where(land, state.deep_soil_temperature + exchanged / DEEP_CAPACITY, state.deep_soil_temperature)
    enthalpy = (SOIL_CAPACITY * (state.soil_temperature - FRESH_FREEZE)
                - LATENT_FUSION * state.land_ice + dt * fluxes.surface_heat - exchanged)
    water = np.where(land, state.soil_water + net_fresh, 0)
    if np.any(water < -1e-8):
        raise ValueError("Land evaporation exceeds the soil water available")
    water = np.maximum(water, 0)
    frozen = np.minimum(water, np.maximum(-enthalpy / LATENT_FUSION, 0))
    soil = np.where(land, FRESH_FREEZE + (enthalpy + LATENT_FUSION * frozen) / SOIL_CAPACITY,
                    state.soil_temperature)
    drainage = np.maximum(0, water - frozen - BUCKET_CAPACITY)
    water -= drainage
    runoff = state.runoff + drainage

    t, s, u, v = advance_ocean(grid, wet, state.ocean_temperature, state.salinity,
                               state.east_current, state.north_current,
                               fluxes.east_stress, fluxes.north_stress, dt)
    capacity = CP * RHO * DEPTH[0]
    marine_energy = capacity * (t[0] - OCEAN_FREEZE) - LATENT_FUSION * state.sea_ice + dt * fluxes.surface_heat
    ice = np.where(wet, np.maximum(0, -marine_energy / LATENT_FUSION), 0)
    t[0] = np.where(wet, OCEAN_FREEZE + np.maximum(0, marine_energy) / capacity, t[0])

    # Distribute runoff over the wet area and apply a fixed-volume virtual salt flux.
    weights = grid.weights[:, None]
    wet_area = np.sum(wet * weights)
    river = np.sum(drainage * weights) / wet_area if wet_area > 0 else 0.0
    freshwater_to_liquid = net_fresh + river - (ice - state.sea_ice)
    s[0] -= np.where(wet, 35.0 * freshwater_to_liquid / (RHO * DEPTH[0]), 0)
    return SurfaceState(land, soil, deep, water, frozen, ice, runoff, t, s, u, v)
