"""Optional compiled column and ocean loops for long integrations on very small grids.

This backend uses the same coefficients and split order as physics.py and
surface.py. Fields are flattened in latitude–longitude (C) order.
"""

import numpy as np
from numba import njit

from .ocean import ALPHA, BETA, CP, DEPTH, GRAVITY, RHO, geometry
from .physics import CP_AIR, EPSILON, G, LV, RD, STEFAN
from .surface import (
    BUCKET_CAPACITY, DEEP_CAPACITY, FRESH_FREEZE, LATENT_FUSION, OCEAN_FREEZE,
    SOIL_CAPACITY, SurfaceState,
)


# Rows 0..6 hold horizontal land/ice fields, rows 7..18 hold three ocean layers each.
LAND, SOIL, DEEP, WATER, FROZEN, ICE, RUNOFF = range(7)
TEMP, SALT, EAST, NORTH = 7, 10, 13, 16


def pack_surface(state):
    return np.vstack([getattr(state, name).reshape(-1, state.land_mask.size)
                      for name in SurfaceState.__dataclass_fields__]).astype(float)


def unpack_surface(packed, grid):
    shape = (grid.nlat, grid.nlon)
    arrays = [packed[i].reshape(shape).copy() for i in range(TEMP)]
    arrays[LAND] = arrays[LAND].astype(bool)
    arrays.extend(packed[i:i+3].reshape((3, *shape)).copy() for i in (TEMP, SALT, EAST, NORTH))
    return SurfaceState(*arrays)


def surface_geometry(grid):
    shape = grid.nlat, grid.nlon
    area, east_len, north_len, dx, dy = geometry(grid)
    coords = (area, east_len, north_len, dx, dy, 2 * grid.rotation * grid.mu[:, None])
    geom = np.stack([np.broadcast_to(a, shape).ravel() for a in coords])
    cell = np.arange(grid.nlat * grid.nlon).reshape(shape)
    east, west = np.roll(cell, -1, axis=1), np.roll(cell, 1, axis=1)
    north, south = np.roll(cell, -1, axis=0), np.roll(cell, 1, axis=0)
    north[-1], south[0] = -1, -1
    return geom, np.stack([a.ravel() for a in (east, west, north, south)])


@njit(cache=True)
def _qs(t, p):
    es = min(611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65)), 0.95 * p)
    return EPSILON * es / (p - (1 - EPSILON) * es)


@njit(cache=True)
def column(t0, q0, u0, v0, ps, edges, surf, solar, ppm, dt):
    """Return finite increments (u,v,T,q) and six surface/TOA fluxes."""
    t, q, u, v = t0.copy(), q0.copy(), u0.copy(), v0.copy()
    levels, cells = t.shape
    flux = np.empty((6, cells))
    p, m, layer, lw, sw, emission = (np.empty(levels), np.empty(levels), np.empty(levels),
                                     np.empty(levels), np.empty(levels), np.empty(levels))
    sigma = 0.5 * (edges[1:] + edges[:-1])
    lw_co2 = 1.25 * (ppm / 280)**0.18
    for j in range(cells):
        land = surf[LAND, j] != 0
        skin = surf[SOIL, j] if land else surf[TEMP, j]
        albedo = (0.22 + 0.40 * min(1.0, surf[FROZEN, j] / 12) if land
                  else 0.07 + 0.53 * min(1.0, surf[ICE, j] / 200))
        thick_cloud = 0.0
        for k in range(levels):
            if t[k, j] < 100 or t[k, j] > 450 or q[k, j] < -1e-12 or q[k, j] > 0.25:
                raise ValueError("physical range exceeded in accelerated atmosphere")
            q[k, j] = max(q[k, j], 0.0)
            ds = edges[k + 1] - edges[k]
            p[k] = sigma[k] * ps[j]
            m[k] = ds * ps[j] / G
            cloud = max(0.0, min(1.0, (q[k, j] / _qs(t[k, j], p[k]) - 0.8) / 0.2))
            thick_cloud = max(thick_cloud, cloud)
            lw[k] = -np.expm1(-ds * (lw_co2 + 45 * q[k, j] + 2 * cloud))
            sw[k] = -np.expm1(-ds * (0.12 + 2 * q[k, j] + 0.08 * cloud))
            emission[k] = STEFAN * t[k, j]**4
        incoming = solar[j] * (1 - (0.05 + 0.28 * thick_cloud))
        sw_down, lw_down = incoming, 0.0
        for k in range(levels):
            layer[k] = sw[k] * sw_down + lw[k] * (lw_down - emission[k])
            sw_down *= 1 - sw[k]
            lw_down = (1 - lw[k]) * lw_down + lw[k] * emission[k]
        sw_up, lw_up = albedo * sw_down, STEFAN * skin**4
        surface_rad = sw_down - sw_up + lw_down - lw_up
        for k in range(levels - 1, -1, -1):
            layer[k] += sw[k] * sw_up + lw[k] * (lw_up - emission[k])
            sw_up *= 1 - sw[k]
            lw_up = (1 - lw[k]) * lw_up + lw[k] * emission[k]
        k = levels - 1
        potential = t[k, j] * (ps[j] / p[k])**(RD / CP_AIR)
        rho_air = ps[j] / (RD * potential)
        gust = np.sqrt(u[k, j]**2 + v[k, j]**2 + 1)
        transfer = min(1.4e-3 * rho_air * gust, 0.5 * m[k] / dt)
        sensible = CP_AIR * transfer * (skin - potential)
        evaporation = transfer * (_qs(skin, ps[j]) - q[k, j])
        if land:
            liquid = max(surf[WATER, j] - surf[FROZEN, j], 0.0)
            if evaporation > 0:
                evaporation *= min(liquid / 45, 1.0)
            evaporation = min(evaporation, liquid / dt)
        evaporation = max(evaporation, -m[k] * q[k, j] / dt)
        tx, ty = transfer * u[k, j], transfer * v[k, j]
        for k in range(levels):
            t[k, j] += dt * layer[k] / (m[k] * CP_AIR)
        t[-1, j] += dt * sensible / (m[-1] * CP_AIR)
        q[-1, j] += dt * evaporation / m[-1]
        u[-1, j] -= dt * tx / m[-1]
        v[-1, j] -= dt * ty / m[-1]
        for upper in range(levels - 2, -1, -1):
            lower = upper + 1
            exponent = 0.16 if q[lower, j] > 0.7 * _qs(t[lower, j], p[lower]) else RD / CP_AIR
            ratio = (p[upper] / p[lower])**exponent
            unstable = t[lower, j] * ratio > t[upper, j]
            rate = (1 + 5 * sigma[lower]**2) / (8 * 86400) + unstable / 7200.0
            if not unstable:
                ratio = (p[upper] / p[lower])**(RD / CP_AIR)
            fraction = -np.expm1(-dt * rate)
            mu, ml = m[upper], m[lower]
            neutral = (mu * t[upper, j] + ml * t[lower, j]) / (mu * ratio + ml)
            heat = fraction * ml * (t[lower, j] - neutral)
            t[upper, j] += heat / mu
            t[lower, j] -= heat / ml
            for tracer in (q, u, v):
                exchange = fraction * mu * ml / (mu + ml) * (tracer[lower, j] - tracer[upper, j])
                tracer[upper, j] += exchange / mu
                tracer[lower, j] -= exchange / ml
        rain = 0.0
        for k in range(levels):
            original_t, original_q = t[k, j], q[k, j]
            amount = 0.0
            for _ in range(5):
                warm = original_t + LV / CP_AIR * amount
                qs = _qs(warm, p[k])
                slope = (_qs(warm + 0.01, p[k]) - qs) / 0.01
                amount += (original_q - amount - qs) / (1 + LV / CP_AIR * slope)
                amount = min(original_q, max(-rain / m[k], amount))
            t[k, j] = original_t + LV / CP_AIR * amount
            q[k, j] = original_q - amount
            rain = max(0.0, rain + m[k] * amount)
        flux[0, j] = surface_rad - sensible - LV * evaporation
        flux[1, j], flux[2, j], flux[3, j], flux[4, j] = rain/dt, evaporation, tx, ty
        flux[5, j] = incoming - sw_up - lw_up
    return u-u0, v-v0, t-t0, q-q0, flux


@njit(cache=True)
def _density(surf, k, j):
    return -ALPHA * (surf[TEMP+k, j] - 278) + BETA * (surf[SALT+k, j] - 35)


@njit(cache=True)
def _ocean(surf, new, flux, geom, neighbours, dt):
    cells = surf.shape[1]
    pressure, gx, gy = np.zeros((3, cells)), np.zeros((3, cells)), np.zeros((3, cells))
    for j in range(cells):
        above = 0.0
        for k in range(3):
            layer = DEPTH[k] * _density(surf, k, j)
            above += layer
            pressure[k, j] = GRAVITY * (above - 0.5 * layer)
    for j in range(cells):
        e, n = neighbours[0, j], neighbours[2, j]
        if surf[LAND, j] == 0:
            for k in range(3):
                if surf[LAND, e] == 0:
                    gx[k, j] = (pressure[k, e] - pressure[k, j]) / geom[3, j]
                if n >= 0 and surf[LAND, n] == 0:
                    gy[k, j] = (pressure[k, n] - pressure[k, j]) / geom[4, j]
    for j in range(cells):
        west, south = neighbours[1, j], neighbours[3, j]
        damp = (1 - surf[LAND, j]) * np.exp(-dt / (10 * 86400))
        cosine, sine = np.cos(geom[5, j] * dt), np.sin(geom[5, j] * dt)
        mean_u, mean_v = 0.0, 0.0
        for k in range(3):
            u = surf[EAST+k, j] - 0.5 * dt * (gx[k, j] + gx[k, west])
            v = surf[NORTH+k, j] - 0.5 * dt * (gy[k, j] + (gy[k, south] if south >= 0 else 0.0))
            if k == 0:
                u += dt * flux[3, j] / (RHO * DEPTH[0])
                v += dt * flux[4, j] / (RHO * DEPTH[0])
            new[EAST+k, j] = damp * (cosine * u + sine * v)
            new[NORTH+k, j] = damp * (cosine * v - sine * u)
            mean_u += DEPTH[k] * new[EAST+k, j]
            mean_v += DEPTH[k] * new[NORTH+k, j]
        for k in range(3):
            new[EAST+k, j] -= mean_u / DEPTH.sum()
            new[NORTH+k, j] -= mean_v / DEPTH.sum()
    # Each east, north and downward face is computed once for both its neighbours.
    east, north, down = np.zeros((3, cells)), np.zeros((3, cells)), np.zeros((3, cells))
    ke, kn, kz = np.zeros((3, cells)), np.zeros((3, cells)), np.zeros((3, cells))
    for j in range(cells):
        e, n = neighbours[0, j], neighbours[2, j]
        if surf[LAND, j] == 0:
            for k in range(3):
                if surf[LAND, e] == 0:
                    east[k, j] = DEPTH[k] * 0.5 * (new[EAST+k, j] + new[EAST+k, e]) * geom[1, j]
                    ke[k, j] = 300 * DEPTH[k] * geom[1, j] / geom[3, j]
                if n >= 0 and surf[LAND, n] == 0:
                    north[k, j] = DEPTH[k] * 0.5 * (new[NORTH+k, j] + new[NORTH+k, n]) * geom[2, j]
                    kn[k, j] = 300 * DEPTH[k] * geom[2, j] / geom[4, j]
                if k < 2:
                    kz[k, j] = 1e-5 * geom[0, j] / (0.5 * (DEPTH[k] + DEPTH[k+1]))
    max_cfl = 0.0
    for j in range(cells):
        w, s = neighbours[1, j], neighbours[3, j]
        net = 0.0
        for k in range(3):
            net += east[k, j] - east[k, w] + north[k, j] - (north[k, s] if s >= 0 else 0.0)
            if k < 2:
                down[k, j] = -net
            bound = abs(east[k, j]) + abs(east[k, w]) + abs(north[k, j]) + ke[k, j] + ke[k, w] + kn[k, j]
            if s >= 0:
                bound += abs(north[k, s]) + kn[k, s]
            if k < 2:
                bound += abs(down[k, j]) + kz[k, j]
            if k > 0:
                bound += abs(down[k-1, j]) + kz[k-1, j]
            max_cfl = max(max_cfl, dt * bound / (DEPTH[k] * geom[0, j]))
    steps = max(1, int(np.ceil(max_cfl / 0.75)))
    if steps > 1000:
        raise ValueError("ocean CFL exceeded in accelerated integration")
    fx, fy, fz = np.zeros((3, cells)), np.zeros((3, cells)), np.zeros((3, cells))
    for key in (TEMP, SALT):
        for _ in range(steps):
            for j in range(cells):
                e, n = neighbours[0, j], neighbours[2, j]
                for k in range(3):
                    val, val_e = new[key+k, j], new[key+k, e]
                    fx[k, j] = east[k, j] * (val if east[k, j] >= 0 else val_e) + ke[k, j] * (val-val_e)
                    if n >= 0:
                        val_n = new[key+k, n]
                        fy[k, j] = north[k, j] * (val if north[k, j] >= 0 else val_n) + kn[k, j] * (val-val_n)
                    if k < 2:
                        val_d = new[key+k+1, j]
                        fz[k, j] = down[k, j] * (val if down[k, j] >= 0 else val_d) + kz[k, j] * (val-val_d)
            for j in range(cells):
                w, s = neighbours[1, j], neighbours[3, j]
                for k in range(3):
                    net_face = -((fx[k, j] - fx[k, w]) + fy[k, j] - (fy[k, s] if s >= 0 else 0.0))
                    if k < 2:
                        net_face -= fz[k, j]
                    if k > 0:
                        net_face += fz[k-1, j]
                    new[key+k, j] += dt / steps * net_face / (DEPTH[k] * geom[0, j])
    for j in range(cells):
        if surf[LAND, j] != 0:
            continue
        for k in (0, 1, 0):
            if _density(new, k, j) > _density(new, k+1, j) + 1e-13:
                for key in (TEMP, SALT):
                    pair = (DEPTH[k] * new[key+k, j] + DEPTH[k+1] * new[key+k+1, j]) / (DEPTH[k]+DEPTH[k+1])
                    new[key+k, j], new[key+k+1, j] = pair, pair
        if (_density(new, 0, j) > _density(new, 1, j) + 1e-13 or
                _density(new, 1, j) > _density(new, 2, j) + 1e-13):
            for key in (TEMP, SALT):
                mean = sum_layer(new, key, j)
                for k in range(3):
                    new[key+k, j] = mean


@njit(cache=True)
def sum_layer(surf, key, cell):
    return (DEPTH[0] * surf[key, cell] + DEPTH[1] * surf[key+1, cell]
            + DEPTH[2] * surf[key+2, cell]) / DEPTH.sum()


@njit(cache=True)
def surface_step(surf, flux, geom, neighbours, dt):
    new = surf.copy()
    _ocean(surf, new, flux, geom, neighbours, dt)
    land_drain, wet_area = 0.0, 0.0
    inv = 1 / SOIL_CAPACITY + 1 / DEEP_CAPACITY
    relaxation = -np.expm1(-5 * inv * dt) / inv
    capacity = CP * RHO * DEPTH[0]
    for j in range(surf.shape[1]):
        fresh = dt * (flux[1, j] - flux[2, j])
        if surf[LAND, j] != 0:
            exchange = (surf[SOIL, j] - surf[DEEP, j]) * relaxation
            new[DEEP, j] += exchange / DEEP_CAPACITY
            heat = (SOIL_CAPACITY * (surf[SOIL, j] - FRESH_FREEZE) - LATENT_FUSION * surf[FROZEN, j]
                    + dt * flux[0, j] - exchange)
            water = surf[WATER, j] + fresh
            if water < -1e-8:
                raise ValueError("land evaporation exceeds soil water")
            water = max(water, 0.0)
            frozen = min(water, max(-heat / LATENT_FUSION, 0.0))
            new[SOIL, j] = FRESH_FREEZE + (heat + LATENT_FUSION * frozen) / SOIL_CAPACITY
            drain = max(0.0, water - frozen - BUCKET_CAPACITY)
            new[WATER, j], new[FROZEN, j] = water - drain, frozen
            new[RUNOFF, j] += drain
            land_drain += drain * geom[0, j]
        else:
            heat = capacity * (new[TEMP, j] - OCEAN_FREEZE) - LATENT_FUSION * surf[ICE, j] + dt * flux[0, j]
            new[ICE, j] = max(0.0, -heat / LATENT_FUSION)
            new[TEMP, j] = OCEAN_FREEZE + max(0.0, heat) / capacity
            wet_area += geom[0, j]
    if wet_area > 0:
        river = land_drain / wet_area
        for j in range(surf.shape[1]):
            if surf[LAND, j] == 0:
                fresh = dt * (flux[1, j] - flux[2, j]) + river - (new[ICE, j] - surf[ICE, j])
                new[SALT, j] -= 35 * fresh / (RHO * DEPTH[0])
    return new
