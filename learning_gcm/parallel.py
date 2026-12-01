"""MPI latitude-band transforms inside a single multilayer primitive-equation integration."""

import argparse
from functools import cached_property
import json

import numpy as np

from .primitive import PrimitiveCore


def latitude_layout(nlat, ranks):
    """Return each rank's number of rings and starting latitude (south to north)."""
    if not 1 <= ranks <= nlat:
        raise ValueError("each MPI rank needs at least one latitude ring")
    whole, remainder = divmod(nlat, ranks)
    counts = np.full(ranks, whole, dtype=int)
    counts[:remainder] += 1
    offsets = np.cumsum(counts) - counts
    return counts, offsets


class MPIPrimitiveCore(PrimitiveCore):
    """Partition horizontal transforms by latitude and matrix solves by harmonic.

    All ranks in comm must enter the same methods in the same order. Grid fields
    at the public interface have the same full-sphere shapes as PrimitiveCore.
    """

    def __init__(self, *args, comm=None, **kwargs):
        from mpi4py import MPI

        self.comm = MPI.COMM_WORLD if comm is None else comm
        self._mpi = MPI
        super().__init__(*args, **kwargs)

    @cached_property
    def layout(self):
        return latitude_layout(self.grid.nlat, self.comm.size)

    @cached_property
    def band(self):
        counts, starts = self.layout
        start = starts[self.comm.rank]
        return slice(start, start + counts[self.comm.rank])

    def _sum(self, contribution):
        result = np.ascontiguousarray(contribution)
        self.comm.Allreduce(self._mpi.IN_PLACE, result, op=self._mpi.SUM)
        return result

    def _fourier(self, local):
        return np.fft.rfft(local, axis=-1, norm="forward")[..., :self.grid.truncation+1]

    def _analyze(self, values):
        fourier = self._fourier(values[..., self.band, :])
        partial = np.einsum("myl,...ym->...ml", self.grid._weighted_basis[:, self.band], fourier)
        return self._sum(partial)

    def _synthesize(self, spectrum, basis=None):
        basis = self.grid._basis if basis is None else basis
        fourier = np.einsum("myl,...ml->...ym", basis[:, self.band], spectrum)
        local = np.fft.irfft(fourier, n=self.grid.nlon, axis=-1, norm="forward")
        # Move latitude first so rings from any number of fields form contiguous messages.
        send = np.ascontiguousarray(np.moveaxis(local, -2, 0), dtype=np.float64)
        full = np.empty((self.grid.nlat, *send.shape[1:]), dtype=np.float64)
        count, offset = self.layout
        ring_size = send.size // send.shape[0]
        self.comm.Allgatherv(send, [full, count*ring_size, offset*ring_size, self._mpi.DOUBLE])
        return np.moveaxis(full, 0, -2)

    def _divergence(self, u, v):
        cos = self._cos[self.band]
        zonal = self._fourier(u[..., self.band, :] / cos)
        meridional = self._fourier(v[..., self.band, :] * cos)
        east = np.einsum("myl,...ym->...ml", self.grid._weighted_basis[:, self.band], zonal)
        north = np.einsum("myl,...ym->...ml", self._weighted_derivative[:, self.band], meridional)
        return self._sum((self.grid._im*east - north) / self.grid.radius)

    @cached_property
    def harmonic_layout(self):
        order, degree = np.triu_indices(self.grid.truncation+1)
        counts, offsets = latitude_layout(len(order), self.comm.size)
        start = offsets[self.comm.rank]
        return order, degree, counts, offsets, slice(start, start+counts[self.comm.rank])

    def _matvec(self, matrix, state):
        # Each vertical solve acts on a single (m,l) column and only needs L_l.
        order, degree, counts, offsets, local = self.harmonic_layout
        coeff = state[:, order[local], degree[local]]
        send = np.ascontiguousarray(np.einsum("kij,jk->ki", matrix[degree[local]], coeff))
        nfields = state.shape[0]
        solved = np.empty((len(degree), nfields), dtype=np.complex128)
        self.comm.Allgatherv(send, [solved, counts*nfields, offsets*nfields, self._mpi.C_DOUBLE_COMPLEX])
        result = np.zeros_like(state)
        result[:, order, degree] = solved.T
        return result


def wave_state(core):
    """An asymmetric, vertically sheared initial state for the parallel comparison."""
    lat = core.grid.latitude[:, None]
    lon = core.grid.longitude
    sigma = core.sigma[:, None, None]
    pattern = np.cos(lat)*np.cos(lon)
    u = (5 + 3*sigma)*np.cos(lat) - 2*np.sin(lon)
    v = 2*np.sin(lat)*np.cos(lon)
    temperature = 223 + 65*sigma + 2*sigma*pattern
    humidity = 0.008*sigma**2*(1 + 0.2*pattern)
    pressure = 100000*(1 + 0.004*pattern)
    return core.from_fields(u, v, temperature, humidity, pressure)


def integrate(core, steps, dt):
    state = wave_state(core)
    previous = None
    for _ in range(steps):
        state, previous = core.step(state, previous, dt)
    return core.fields(state)


def compare(truncation, levels, steps, dt, comm=None):
    """Run MPI and serial trajectories. Rank zero returns the comparison, others None."""
    from mpi4py import MPI

    if steps < 1 or dt <= 0 or not np.isfinite(dt):
        raise ValueError("steps and dt must be positive")
    mpi_core = MPIPrimitiveCore(truncation, levels, comm=comm)
    comm = mpi_core.comm
    comm.Barrier()
    start = MPI.Wtime()
    parallel = integrate(mpi_core, steps, dt)
    elapsed = comm.reduce(MPI.Wtime()-start, op=MPI.MAX, root=0)
    if comm.rank != 0:
        return None
    serial_core = PrimitiveCore(truncation, levels)
    start = MPI.Wtime()
    serial = integrate(serial_core, steps, dt)
    serial_seconds = MPI.Wtime()-start
    difference = {name: float(np.max(np.abs(parallel[name]-serial[name]))) for name in serial}
    limits = {"u": 1e-8, "v": 1e-8, "temperature": 1e-8, "humidity": 1e-12, "surface_pressure": 1e-6}
    return {
        "ranks": comm.size, "latitude_counts": mpi_core.layout[0].tolist(),
        "spectral_mode_counts": mpi_core.harmonic_layout[2].tolist(),
        "truncation": truncation, "levels": levels, "steps": steps, "dt_seconds": dt,
        "mpi_seconds": elapsed, "serial_seconds": serial_seconds,
        "max_abs_difference": difference, "absolute_tolerances_si": limits,
        "passed": all(difference[name] <= limit for name, limit in limits.items()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truncation", type=int, default=5)
    parser.add_argument("--levels", type=int, default=3)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--dt", type=float, default=600)
    args = parser.parse_args()
    if min(args.truncation, args.levels, args.steps) < 1 or args.dt <= 0 or not np.isfinite(args.dt):
        parser.error("truncation, levels, steps and finite dt must be positive")
    try:
        report = compare(args.truncation, args.levels, args.steps, args.dt)
    except (ImportError, RuntimeError) as exc:
        parser.exit(2, f"Unable to start MPI: {exc}\nSee docs/chapter-07.md for runtime setup.\n")
    except ValueError as exc:
        parser.error(str(exc))
    if report is not None:
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
