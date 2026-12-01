"""Column physics with explicit air–surface fluxes (SI units, levels top first)."""

from dataclasses import dataclass

import numpy as np

from .ocean import divergence, geometry, south
from .surface import SurfaceFluxes, surface_albedo, surface_temperature


CP_AIR = 1004.0
RD = 287.0
G = 9.80665
LV = 2.5e6
STEFAN = 5.670374419e-8
EPSILON = 0.622


@dataclass
class PhysicsChange:
    temperature: np.ndarray
    humidity: np.ndarray
    east_wind: np.ndarray
    north_wind: np.ndarray
    fluxes: SurfaceFluxes


def saturation_humidity(temperature, pressure):
    """Liquid-water saturation specific humidity, kg/kg, with pressure in Pa."""
    vapor_pressure = 611.2 * np.exp(17.67 * (temperature - 273.15) / (temperature - 29.65))
    vapor_pressure = np.minimum(vapor_pressure, 0.95 * pressure)
    return EPSILON * vapor_pressure / (pressure - (1 - EPSILON) * vapor_pressure)


def radiation(temperature, humidity, pressure, sigma_edges, skin, albedo, solar, co2_ppm):
    """Return layer radiative convergence, surface net and TOA net (W/m²)."""
    if not np.isfinite(co2_ppm) or co2_ppm <= 0:
        raise ValueError("CO2 must be a positive concentration in ppm")
    thickness = np.diff(sigma_edges)[:, None, None]
    rh = humidity / saturation_humidity(temperature, pressure)
    cloud = np.clip((rh - 0.80) / 0.20, 0, 1)
    lw = -np.expm1(-thickness * (1.25 * (co2_ppm / 280)**0.18 + 45 * humidity + 2.0 * cloud))
    sw = -np.expm1(-thickness * (0.12 + 2 * humidity + 0.08 * cloud))
    incoming = solar * (1 - (0.05 + 0.28 * cloud.max(axis=0)))
    layer_heat = np.zeros_like(temperature)
    sw_down = incoming
    lw_down = np.zeros_like(skin)
    emission = STEFAN * temperature**4
    for k in range(len(temperature)):
        layer_heat[k] += sw[k] * sw_down + lw[k] * (lw_down - emission[k])
        sw_down = (1 - sw[k]) * sw_down
        lw_down = (1 - lw[k]) * lw_down + lw[k] * emission[k]
    sw_up = albedo * sw_down
    lw_up = STEFAN * skin**4
    surface_net = sw_down - sw_up + lw_down - lw_up
    for k in reversed(range(len(temperature))):
        layer_heat[k] += sw[k] * sw_up + lw[k] * (lw_up - emission[k])
        sw_up = (1 - sw[k]) * sw_up
        lw_up = (1 - lw[k]) * lw_up + lw[k] * emission[k]
    return layer_heat, surface_net, incoming - sw_up - lw_up


def horizontal_diffusion(field, mass, grid, dt, diffusivity=1e4):
    """Mix cell pairs on a closed sphere; preserve each layer's mass-weighted integral."""
    if diffusivity < 0 or dt < 0:
        raise ValueError("Diffusion coefficient and duration must be nonnegative")
    area, east_len, north_len, dx, dy = geometry(grid)
    east = diffusivity * east_len / dx * np.minimum(mass, np.roll(mass, -1, -1))
    north = diffusivity * north_len / dy * np.minimum(mass, np.roll(mass, -1, -2))
    capacity = area * mass
    total = east + np.roll(east, 1, -1) + north + south(north)
    steps = max(1, int(np.ceil(dt * np.max(total / capacity) / 0.8)))
    result = field.copy()
    for _ in range(steps):
        fx = east * (result - np.roll(result, -1, -1))
        fy = north * (result - np.roll(result, -1, -2))
        result -= dt / steps * divergence(fx, fy) / capacity
    return result


def mix_columns(t, q, u, v, pressure, mass, sigma_mid, dt):
    """Mix adjacent layers, preserving column enthalpy, vapour and horizontal momentum."""
    for k in range(len(t) - 2, -1, -1):
        upper, lower = k, k + 1
        humid = q[lower] > 0.7 * saturation_humidity(t[lower], pressure[lower])
        # A moist convecting column has a shallower temperature lapse than a dry one.
        exponent = np.where(humid, 0.16, RD / CP_AIR)
        ratio = (pressure[upper] / pressure[lower])**exponent
        unstable = t[lower] * ratio > t[upper]
        rate = (1 + 5 * sigma_mid[lower]**2) / (8 * 86400) + unstable / 7200.0
        fraction = -np.expm1(-dt * rate)
        mu, ml = mass[upper], mass[lower]
        # Only unstable pairs receive buoyant heat redistribution; background
        # diffusive transport acts on dry potential temperature.
        ratio = np.where(unstable, ratio, (pressure[upper] / pressure[lower])**(RD / CP_AIR))
        neutral_lower = (mu * t[upper] + ml * t[lower]) / (mu * ratio + ml)
        heat = fraction * ml * (t[lower] - neutral_lower)
        t[upper] += heat / mu
        t[lower] -= heat / ml
        for tracer in (q, u, v):
            exchange = fraction * (mu * ml / (mu + ml)) * (tracer[lower] - tracer[upper])
            tracer[upper] += exchange / mu
            tracer[lower] -= exchange / ml


def moist_adjustment(t, q, pressure, mass):
    """Condense or re-evaporate falling rain, conserving cp*T + Lv*q pointwise."""
    rain = np.zeros(t.shape[1:])
    for k in range(len(t)):
        original_t, original_q = t[k].copy(), q[k].copy()
        # Only previously fallen condensate is available for evaporation here.
        lower = -rain / mass[k]
        amount = np.zeros_like(rain)
        for _ in range(5):
            warm = original_t + LV / CP_AIR * amount
            qs = saturation_humidity(warm, pressure[k])
            slope = (saturation_humidity(warm + 0.01, pressure[k]) - qs) / 0.01
            residual = original_q - amount - qs
            amount = np.clip(amount + residual / (1 + LV / CP_AIR * slope), lower, original_q)
        t[k] = original_t + LV / CP_AIR * amount
        q[k] = original_q - amount
        rain = np.maximum(0, rain + mass[k] * amount)
    return rain


def column_physics(temperature, humidity, east_wind, north_wind, surface_pressure,
                   sigma_edges, surface, incoming_solar, co2_ppm, dt, *, grid=None):
    """Return increments over dt; evaluate air and surface fluxes from the same state.

    Set grid to the SpectralGrid to include finite-volume horizontal diffusion.
    Leaving it unset gives independent columns, suitable for a domain-decomposed
    call or a solver which handles its own horizontal spectral dissipation.
    """
    edges = np.asarray(sigma_edges, dtype=float)
    ps = np.asarray(surface_pressure, dtype=float)
    arrays = [np.asarray(x, dtype=float) for x in (temperature, humidity, east_wind, north_wind)]
    solar = np.broadcast_to(incoming_solar, ps.shape)
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Atmospheric step must be positive seconds")
    if (edges.ndim != 1 or len(edges) < 2 or edges[0] < 0 or not np.isclose(edges[-1], 1)
            or not np.all(np.diff(edges) > 0) or ps.shape != surface.land_mask.shape
            or min(ps.shape) < 1 or np.any(ps <= 0) or not np.isfinite(ps).all()):
        raise ValueError("Invalid pressure field or sigma interfaces")
    shape = (len(edges) - 1, *ps.shape)
    if any(x.shape != shape or not np.isfinite(x).all() for x in arrays):
        raise ValueError("Column state must be finite and shaped (level,latitude,longitude)")
    if (np.any(arrays[0] < 100) or np.any(arrays[0] > 450) or np.any(arrays[1] < -1e-12)
            or np.any(arrays[1] > 0.25) or np.any(solar < 0) or not np.isfinite(solar).all()):
        raise ValueError("Invalid column temperature, humidity or incident sunlight")
    t, q, u, v = (x.copy() for x in arrays)
    q = np.maximum(q, 0)
    sigma = (edges[1:] + edges[:-1]) / 2
    pressure = sigma[:, None, None] * ps
    mass = np.diff(edges)[:, None, None] * ps / G
    skin = surface_temperature(surface)
    radiative, surface_rad, toa_net = radiation(t, q, pressure, edges, skin, surface_albedo(surface), solar, co2_ppm)
    # Use a surface-pressure-referenced air temperature for the sensible flux.
    potential = t[-1] * (ps / pressure[-1])**(RD / CP_AIR)
    rho_air = ps / (RD * potential)
    gust = np.sqrt(u[-1]**2 + v[-1]**2 + 1.0)
    transfer = np.minimum(1.4e-3 * rho_air * gust, 0.5 * mass[-1] / dt)
    sensible = CP_AIR * transfer * (skin - potential)
    liquid = np.maximum(surface.soil_water - surface.land_ice, 0)
    availability = np.where(surface.land_mask, np.clip(liquid / 45.0, 0, 1), 1)
    exchange = transfer * (saturation_humidity(skin, ps) - q[-1])
    evaporation = np.where(exchange > 0, availability * exchange, exchange)
    evaporation = np.where(surface.land_mask, np.minimum(evaporation, liquid / dt), evaporation)
    evaporation = np.maximum(evaporation, -mass[-1] * q[-1] / dt)
    tau_x, tau_y = transfer * u[-1], transfer * v[-1]
    t += dt * radiative / (mass * CP_AIR)
    t[-1] += dt * sensible / (mass[-1] * CP_AIR)
    q[-1] += dt * evaporation / mass[-1]
    u[-1] -= dt * tau_x / mass[-1]
    v[-1] -= dt * tau_y / mass[-1]
    if grid is not None:
        t, q, u, v = (horizontal_diffusion(field, mass, grid, dt) for field in (t, q, u, v))
    mix_columns(t, q, u, v, pressure, mass, sigma, dt)
    precipitation = moist_adjustment(t, q, pressure, mass) / dt
    fluxes = SurfaceFluxes(surface_rad - sensible - LV * evaporation, precipitation,
                          evaporation, tau_x, tau_y, toa_net)
    return PhysicsChange(t - arrays[0], q - arrays[1], u - arrays[2], v - arrays[3], fluxes)
