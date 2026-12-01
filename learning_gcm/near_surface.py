"""Neutral surface-layer air-temperature diagnostic, independent of the forecast integrator."""

import numpy as np

from .physics import CP_AIR, G, RD
from .surface import surface_temperature


LAND_THERMAL_ROUGHNESS_M = 0.01
WATER_THERMAL_ROUGHNESS_M = 0.0001
ICE_THERMAL_ROUGHNESS_M = 0.001


def neutral_air_temperature(skin, lowest_air, lowest_sigma, thermal_roughness, height_m=2.0):
    """Interpolate surface-referenced potential temperature and convert to air T at height."""
    skin, lowest_air, rough = np.broadcast_arrays(skin, lowest_air, thermal_roughness)
    if (not np.isfinite(lowest_sigma) or not 0 < lowest_sigma < 1 or not np.isfinite(height_m)
            or height_m < 0 or np.any(rough <= 0) or not np.isfinite(rough).all()):
        raise ValueError("invalid sigma, diagnostic height or thermal roughness")
    if (not np.isfinite(skin).all() or not np.isfinite(lowest_air).all()
            or np.any(skin <= 0) or np.any(lowest_air <= 0)):
        raise ValueError("diagnostic temperatures must be positive and finite in kelvin")
    # The hydrostatic core treats each layer's dry temperature as constant.
    height_scale = RD * lowest_air / G
    level_height = -height_scale * np.log(lowest_sigma)
    if np.any(height_m > level_height * (1 + 1e-13)):
        raise ValueError("requested height exceeds the lowest model level")
    weight = np.log1p(height_m / rough) / np.log1p(level_height / rough)
    theta_low = lowest_air * lowest_sigma**(-RD / CP_AIR)
    theta = skin + weight * (theta_low - skin)
    return theta * np.exp(-(RD / CP_AIR) * height_m / height_scale)


def air_temperature_2m(state, lowest_air, lowest_sigma):
    ice_fraction = np.clip(state.sea_ice / 200.0, 0, 1)
    # Blend the roughness logarithm across the model's fractional sea ice.
    ocean = WATER_THERMAL_ROUGHNESS_M * (ICE_THERMAL_ROUGHNESS_M / WATER_THERMAL_ROUGHNESS_M)**ice_fraction
    rough = np.where(state.land_mask, LAND_THERMAL_ROUGHNESS_M, ocean)
    return neutral_air_temperature(surface_temperature(state), lowest_air, lowest_sigma, rough)
