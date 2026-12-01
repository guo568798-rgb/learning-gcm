"""Three-layer rigid-lid teaching ocean on the atmospheric Gaussian cells."""

import numpy as np


DEPTH = np.array([50.0, 150.0, 500.0])  # metres
RHO = 1025.0
CP = 3990.0
GRAVITY = 9.80665
ALPHA = 2e-4
BETA = 7.6e-4


def density_anomaly(temperature, salinity):
    """Fractional anomaly with a linear equation of state (salinity in g/kg)."""
    return -ALPHA * (temperature - 278.0) + BETA * (salinity - 35.0)


def geometry(grid):
    dlambda = 2 * np.pi / grid.nlon
    mu_edge = np.r_[-1.0, -1.0 + np.cumsum(grid.weights)]
    mu_edge[-1] = 1.0
    edge_lat = np.arcsin(np.clip(mu_edge, -1, 1))
    area = (grid.radius**2 * dlambda * grid.weights)[:, None]
    east_length = (grid.radius * np.diff(edge_lat))[:, None]
    north_length = (grid.radius * dlambda * np.cos(edge_lat[1:]))[:, None]
    north_length[-1] = 0
    dx = (grid.radius * dlambda * np.cos(grid.latitude))[:, None]
    dy = (grid.radius * np.r_[np.diff(grid.latitude), 1.0])[:, None]
    return area, east_length, north_length, dx, dy


def south(face):
    """Move each north-face flux to the next cell's south face; poles are closed."""
    result = np.zeros_like(face)
    result[..., 1:, :] = face[..., :-1, :]
    return result


def divergence(east, north):
    return east - np.roll(east, 1, axis=-1) + north - south(north)


def conservative_vertical_adjustment(temperature, salinity, wet):
    """Mix each statically unstable connected block by thickness, preserving both tracers."""
    # With three layers there are only two interfaces. After a pair is mixed,
    # an instability with its neighbour requires mixing the full column.
    depth = DEPTH[:, None, None]
    for k in (0, 1, 0):
        anomaly = density_anomaly(temperature, salinity)
        invert = wet & (anomaly[k] > anomaly[k + 1] + 1e-13)
        for tracer in (temperature, salinity):
            pair = (depth[k] * tracer[k] + depth[k + 1] * tracer[k + 1]) / (depth[k] + depth[k + 1])
            tracer[k] = np.where(invert, pair, tracer[k])
            tracer[k + 1] = np.where(invert, pair, tracer[k + 1])
    anomaly = density_anomaly(temperature, salinity)
    remaining = wet & np.any(anomaly[:-1] > anomaly[1:] + 1e-13, axis=0)
    for tracer in (temperature, salinity):
        mean = np.sum(depth * tracer, axis=0) / DEPTH.sum()
        tracer[:] = np.where(remaining, mean, tracer)


def advance_ocean(grid, wet, temperature, salinity, east_current, north_current,
                  east_stress, north_stress, dt):
    """Advance currents and conservative 3-D tracer transport, without external tracer fluxes."""
    area, east_len, north_len, dx, dy = geometry(grid)
    h = DEPTH[:, None, None]
    volume = h * area
    wet_e = wet & np.roll(wet, -1, axis=-1)
    wet_n = wet & np.roll(wet, -1, axis=-2)
    wet_n[-1] = False
    buoy = density_anomaly(temperature, salinity)
    pressure = GRAVITY * (np.cumsum(h * buoy, axis=0) - 0.5 * h * buoy)
    gx = wet_e * (np.roll(pressure, -1, -1) - pressure) / dx
    gy = wet_n * (np.roll(pressure, -1, -2) - pressure) / dy
    ustar = east_current - dt * 0.5 * (gx + np.roll(gx, 1, -1))
    vstar = north_current - dt * 0.5 * (gy + south(gy))
    ustar[0] += dt * east_stress / (RHO * DEPTH[0])
    vstar[0] += dt * north_stress / (RHO * DEPTH[0])
    angle = 2 * grid.rotation * grid.mu[:, None] * dt
    damping = wet * np.exp(-dt / (10 * 86400))
    u = damping * (np.cos(angle) * ustar + np.sin(angle) * vstar)
    v = damping * (np.cos(angle) * vstar - np.sin(angle) * ustar)

    # Remove the depth-mean flow (a baroclinic, rigid-lid closure).
    u -= np.sum(h * u, axis=0) / DEPTH.sum()
    v -= np.sum(h * v, axis=0) / DEPTH.sum()
    east = h * 0.5 * (u + np.roll(u, -1, -1)) * east_len * wet_e
    north = h * 0.5 * (v + np.roll(v, -1, -2)) * north_len * wet_n
    down = -np.cumsum(divergence(east, north), axis=0)[:-1]
    # Diffusion conductances, in cubic metres per second.
    k_e = 300.0 * h * east_len / dx * wet_e
    k_n = 300.0 * h * north_len / dy * wet_n
    k_z = 1e-5 * area * wet / (0.5 * (h[:-1] + h[1:]))
    horizontal = (abs(east) + np.roll(abs(east), 1, -1) + abs(north) + south(abs(north))
                  + k_e + np.roll(k_e, 1, -1) + k_n + south(k_n))
    outgoing = horizontal.copy()
    outgoing[:-1] += abs(down) + k_z
    outgoing[1:] += abs(down) + k_z
    substeps = max(1, int(np.ceil(dt * np.max(outgoing / volume) / 0.75)))
    if substeps > 1000:
        raise ValueError("Ocean CFL requires more than 1000 substeps; shorten the coupling interval")

    def transport(field):
        current = field.copy()
        for _ in range(substeps):
            east_neighbour = np.roll(current, -1, -1)
            north_neighbour = np.roll(current, -1, -2)
            fx = east * np.where(east >= 0, current, east_neighbour) + k_e * (current - east_neighbour)
            fy = north * np.where(north >= 0, current, north_neighbour) + k_n * (current - north_neighbour)
            fz = down * np.where(down >= 0, current[:-1], current[1:]) + k_z * (current[:-1] - current[1:])
            net = -divergence(fx, fy)
            net[:-1] -= fz
            net[1:] += fz
            current += (dt / substeps) * net / volume
        return current

    t, s = transport(temperature), transport(salinity)
    conservative_vertical_adjustment(t, s, wet)
    return t, s, u, v
