"""Dense, JIT-compiled evaluation of PrimitiveCore on tiny triangular grids for long runs.

The transform matrices are tabulated from the ordinary core, including vector
projection conventions. The public spectral state and gridded SI quantities are
identical to that core. These dense maps are intended for T1/T2 only.
"""

from typing import NamedTuple

import numpy as np
from numba import njit


class Coefficients(NamedTuple):
    modes: np.ndarray
    synth: np.ndarray
    analyze: np.ndarray
    dx: np.ndarray
    dy: np.ndarray
    wind_x: np.ndarray
    wind_y: np.ndarray
    div_x: np.ndarray
    div_y: np.ndarray
    k2: np.ndarray
    hydro: np.ndarray
    topo: np.ndarray
    ds: np.ndarray
    sigma: np.ndarray
    coriolis: np.ndarray
    base: np.ndarray
    center: np.ndarray
    rate: np.ndarray
    rd: float
    kappa: float
    p0: float
    dt: float


def prepare(core, dt):
    """Tabulate the scalar/vector maps and both fixed predictor-corrector solves."""
    if core.grid.truncation > 2 or dt <= 0 or not np.isfinite(dt):
        raise ValueError("the dense backend supports T1/T2 and a finite positive fixed dt")
    modes = [(m, l, imaginary) for m in range(core.grid.truncation+1)
             for l in range(m, core.grid.truncation+1) for imaginary in range(1+int(m != 0))]
    template = np.zeros((len(modes), *core.grid.shape), complex)
    for h, (m, l, imaginary) in enumerate(modes):
        template[h, m, l] = 1j if imaginary else 1.0
    eye = np.eye(np.prod(core.grid_shape)).reshape((-1, *core.grid_shape))
    zero = np.zeros_like(eye)

    def packed(spectrum):
        return np.stack([(spectrum[..., m, l].imag if i else spectrum[..., m, l].real)
                         for m, l, i in modes], axis=-1)

    def columns(fields):
        return np.ascontiguousarray(fields.reshape((len(fields), -1)).T)

    degree = np.array([l for _, l, _ in modes])
    dx, dy = map(columns, core._gradient(template))
    base, center, rate = [], [], []
    identity = np.eye(core.state_shape[0])
    for h in (dt/2, dt):
        inv = np.linalg.inv(identity - 0.5*h*core._implicit)
        base.append(inv @ (identity + 0.5*h*core._implicit))
        center.append(-h * (inv @ core._waves))
        rate.append(h*inv)
    return Coefficients(
        np.asarray(modes, dtype=np.int64), columns(core._synthesize(template)),
        np.ascontiguousarray(packed(core._analyze(eye)).T), dx, dy,
        dx*core.grid._inverse_laplacian[degree], dy*core.grid._inverse_laplacian[degree],
        np.ascontiguousarray(packed(core._divergence(eye, zero)).T),
        np.ascontiguousarray(packed(core._divergence(zero, eye)).T),
        core._k2[degree], core._hydro, packed(core._topography),
        core.ds, core.sigma, np.broadcast_to(core._f, core.grid_shape).flatten(),
        np.array(base), np.array(center), np.array(rate), core.rd, core.rd/core.cp,
        core.reference_pressure, float(dt))


@njit(cache=True)
def _pack(state, c):
    result = np.empty((state.shape[0], len(c.modes)))
    for m_idx in range(len(c.modes)):
        m, l, imaginary = c.modes[m_idx]
        for field in range(len(state)):
            v = state[field, m, l]
            result[field, m_idx] = v.imag if imaginary else v.real
    return result


@njit(cache=True)
def _unpack(packed, state, c):
    result = np.zeros_like(state)
    for idx in range(len(c.modes)):
        m, l, imaginary = c.modes[idx]
        for field in range(len(packed)):
            result[field, m, l] += 1j*packed[field, idx] if imaginary else packed[field, idx]
    return result


@njit(cache=True)
def _map(matrix, fields):
    result = np.zeros((len(fields), matrix.shape[0]))
    for level in range(len(fields)):
        for row in range(matrix.shape[0]):
            value = 0.0
            for col in range(matrix.shape[1]):
                value += matrix[row, col]*fields[level, col]
            result[level, row] = value
    return result


@njit(cache=True)
def _div(u, v, c):
    return _map(c.div_x, u) + _map(c.div_y, v)


@njit(cache=True)
def _fields(x, c):
    n = len(c.ds)
    grid = _map(c.synth, x[2*n:])
    p = grid[-1]
    if p.min() <= 0 or not np.isfinite(p).all():
        raise ValueError("invalid surface pressure in dense primitive step")
    u = _map(c.wind_x, x[n:2*n]) - _map(c.wind_y, x[:n])
    v = _map(c.wind_y, x[n:2*n]) + _map(c.wind_x, x[:n])
    return u, v, grid[:n], grid[n:2*n] / p, p


@njit(cache=True)
def _tendency(x, c):
    n = len(c.ds)
    u, v, t, q, p = _fields(x, c)
    nc = len(p)
    mass_div = _div(p*u, p*v, c)
    result = np.zeros_like(x)
    for k in range(n):
        result[-1] -= c.ds[k]*mass_div[k]
    dp = _map(c.synth, result[-1:])[0]
    mass_div_grid = _map(c.synth, mass_div)
    flux = np.zeros((n+1, nc))
    for k in range(n-1):
        flux[k+1] = flux[k] - c.ds[k]*(mass_div_grid[k]+dp)
    px, py = _map(c.dx, x[-1:])[0], _map(c.dy, x[-1:])[0]
    tx, ty = _map(c.dx, x[2*n:3*n]), _map(c.dy, x[2*n:3*n])
    absolute = _map(c.synth, x[:n]) + c.coriolis
    ax, ay, heating, water = np.empty_like(u), np.empty_like(u), np.empty_like(u), np.empty_like(u)
    for k in range(n):
        above, below = max(0, k-1), min(n-1, k+1)
        for j in range(nc):
            top, bottom = flux[k, j], flux[k+1, j]
            inv = 0.5 / (c.ds[k]*p[j])
            au = inv*(bottom*(u[below,j]-u[k,j]) + top*(u[k,j]-u[above,j]))
            av = inv*(bottom*(v[below,j]-v[k,j]) + top*(v[k,j]-v[above,j]))
            at = inv*(bottom*(t[below,j]-t[k,j]) + top*(t[k,j]-t[above,j]))
            water[k,j] = (bottom*(q[k,j]+q[below,j]) - top*(q[k,j]+q[above,j])) / (2*c.ds[k])
            ax[k,j] = absolute[k,j]*v[k,j] - c.rd*t[k,j]*px[j]/p[j] - au
            ay[k,j] = -absolute[k,j]*u[k,j] - c.rd*t[k,j]*py[j]/p[j] - av
            omega = (dp[j] + u[k,j]*px[j] + v[k,j]*py[j] + 0.5*(top+bottom)/c.sigma[k])/p[j]
            heating[k,j] = -u[k,j]*tx[k,j] - v[k,j]*ty[k,j] - at + c.kappa*t[k,j]*omega
    bernoulli = _map(c.analyze, 0.5*(u*u+v*v)) + c.topo
    for k in range(n):
        for other in range(k, n):
            bernoulli[k] += c.rd*c.hydro[k, other]*x[2*n+other]
    result[:n] = _div(ay, -ax, c)
    result[n:2*n] = _div(ax, ay, c) + c.k2*bernoulli
    result[2*n:3*n] = _map(c.analyze, heating)
    result[3*n:4*n] = -_div(p*q*u, p*q*v, c) - _map(c.analyze, water)
    return result


@njit(cache=True)
def _positive(x, c):
    n = len(c.ds)
    water = x[3*n:4*n]
    grid = _map(c.synth, water)
    for k in range(n):
        lower = grid[k].min()
        mean = water[k, 0]/np.sqrt(2.0)
        if mean < -1e-13:
            raise ValueError("negative global layer water")
        if lower < 0:
            avg = max(mean, 0.0)
            water[k] *= avg/max(avg-lower, np.finfo(np.float64).tiny)
            water[k, 0] = np.sqrt(2.0)*avg


@njit(cache=True)
def _imex(base, center, phase, c):
    forcing = _tendency(center, c)
    result = np.zeros_like(base)
    for idx in range(len(c.modes)):
        degree = c.modes[idx, 1]
        for i in range(len(base)):
            for j in range(len(base)):
                result[i,idx] += (c.base[phase,degree,i,j]*base[j,idx]
                                  + c.center[phase,degree,i,j]*center[j,idx]
                                  + c.rate[phase,degree,i,j]*forcing[j,idx])
    return result


@njit(cache=True)
def dry_step(state, coeffs, dt):
    """Advance the operator-split one-step dynamics and expose flattened grid fields."""
    if dt != coeffs.dt:
        raise ValueError("dt differs from the prepared implicit matrices")
    x = _pack(state, coeffs)
    half = _imex(x, x, 0, coeffs)
    updated = _imex(x, half, 1, coeffs)
    if not np.isfinite(updated).all():
        raise ValueError("nonfinite dense primitive step")
    _positive(updated, coeffs)
    u, v, t, q, p = _fields(updated, coeffs)
    return _unpack(updated, state, coeffs), u, v, t, q, p*coeffs.p0


@njit(cache=True)
def apply_physics(dry, du, dv, delta_t, delta_q, coeffs):
    """Add resolved SI increments and apply the standard layer-wise water limiter."""
    x = _pack(dry, coeffs)
    n = len(coeffs.ds)
    p = _map(coeffs.synth, x[-1:])[0]
    x[:n] += _div(dv, -du, coeffs)
    x[n:2*n] += _div(du, dv, coeffs)
    x[2*n:3*n] += _map(coeffs.analyze, delta_t)
    x[3*n:4*n] += _map(coeffs.analyze, p*delta_q)
    _positive(x, coeffs)
    return _unpack(x, dry, coeffs)
