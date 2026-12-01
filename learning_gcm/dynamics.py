"""An inviscid, nondivergent barotropic atmosphere on a rotating sphere.

Grid fields have axes (latitude, longitude), south to north and east from zero.
Spectral arrays have axes (zonal order m, total degree l), keeping 0 <= m <= l.
The omitted negative-m terms are fixed by the reality of the physical field.
"""

import math
from numbers import Integral

import numpy as np


def _legendre_basis(mu, truncation):
    """Return meridionally orthonormal associated Legendre functions and d/dmu."""
    count = truncation + 1
    basis = np.zeros((count, len(mu), count))
    derivative = np.zeros_like(basis)
    basis[0, :, 0] = 1 / math.sqrt(2)
    cos_latitude = np.sqrt(1 - mu**2)
    for m in range(count):
        if m:
            factor = -math.sqrt((2 * m + 1) / (2 * m))
            basis[m, :, m] = factor * cos_latitude * basis[m - 1, :, m - 1]
        previous_factor = None
        for degree in range(m + 1, count):
            factor = math.sqrt((4 * degree**2 - 1) / (degree**2 - m**2))
            term = mu * basis[m, :, degree - 1]
            if previous_factor is not None:
                term -= basis[m, :, degree - 2] / previous_factor
            basis[m, :, degree] = factor * term
            previous_factor = factor

        for degree in range(max(m, 1), count):
            numerator = -degree * mu * basis[m, :, degree]
            if degree > m:
                coupling = math.sqrt((degree**2 - m**2) * (2 * degree + 1) / (2 * degree - 1))
                numerator += coupling * basis[m, :, degree - 1]
            derivative[m, :, degree] = numerator / (1 - mu**2)
    return basis, derivative


class SpectralGrid:
    """Triangular spectral truncation with a quadratic Gaussian transform grid."""

    def __init__(self, truncation=21, radius=6.371e6, rotation=7.292115e-5):
        if not isinstance(truncation, Integral) or isinstance(truncation, bool) or truncation < 1:
            raise ValueError("truncation must be a positive integer")
        if not np.isfinite(radius) or radius <= 0 or not np.isfinite(rotation):
            raise ValueError("radius must be positive and rotation must be finite")
        self.truncation = int(truncation)
        self.radius = float(radius)
        self.rotation = float(rotation)
        self.shape = (self.truncation + 1, self.truncation + 1)
        # Resolve all quadratic products which can project back into l <= T.
        self.nlat = (3 * self.truncation + 2) // 2
        self.nlon = 2 * (3 * self.truncation // 2 + 1)
        self.mu, self.weights = np.polynomial.legendre.leggauss(self.nlat)
        self.latitude = np.arcsin(self.mu)
        self.longitude = np.arange(self.nlon) * (2 * np.pi / self.nlon)
        self._cos_lat = np.sqrt(1 - self.mu[:, None] ** 2)
        self._basis, self._basis_dmu = _legendre_basis(self.mu, self.truncation)
        self._weighted_basis = self._basis * self.weights[None, :, None]
        degrees = np.arange(self.truncation + 1, dtype=float)
        self._im = 1j * degrees[:, None]
        self._inverse_laplacian = np.zeros_like(degrees)
        self._inverse_laplacian[1:] = -self.radius**2 / (degrees[1:] * (degrees[1:] + 1))

    def _spectrum(self, coefficients):
        values = np.asarray(coefficients)
        if values.shape != self.shape:
            raise ValueError(f"expected spectral shape {self.shape}")
        return values

    def analyze(self, field):
        """Project a real grid field onto harmonics through degree T."""
        field = np.asarray(field)
        if field.shape != (self.nlat, self.nlon) or np.iscomplexobj(field):
            raise ValueError(f"expected a real grid field of shape {(self.nlat, self.nlon)}")
        fourier = np.fft.rfft(field, axis=1, norm="forward")[:, :self.truncation + 1]
        return np.einsum("mjl,jm->ml", self._weighted_basis, fourier)

    def _on_grid(self, basis, coefficients):
        fourier = np.einsum("mjl,ml->jm", basis, coefficients)
        return np.fft.irfft(fourier, n=self.nlon, axis=1, norm="forward")

    def synthesize(self, coefficients):
        """Recover the real field, including its conjugate Fourier modes."""
        return self._on_grid(self._basis, self._spectrum(coefficients))

    def streamfunction(self, vorticity):
        """Invert the spherical Laplacian, taking the mean streamfunction as zero."""
        return self._spectrum(vorticity) * self._inverse_laplacian

    def _derivatives(self, coefficients):
        dlon = self._on_grid(self._basis, self._im * coefficients)
        dmu = self._on_grid(self._basis_dmu, coefficients)
        return dlon, dmu

    def winds(self, vorticity):
        """Return eastward and northward physical velocities in metres per second."""
        psi_lon, psi_mu = self._derivatives(self.streamfunction(vorticity))
        return -self._cos_lat * psi_mu / self.radius, psi_lon / (self.radius * self._cos_lat)

    def tendency(self, vorticity):
        """Advect absolute vorticity, returning d(relative vorticity)/dt in s^-2."""
        vorticity = self._spectrum(vorticity)
        psi_lon, psi_mu = self._derivatives(self.streamfunction(vorticity))
        zeta_lon, zeta_mu = self._derivatives(vorticity)
        jacobian = psi_lon * (zeta_mu + 2 * self.rotation) - psi_mu * zeta_lon
        tendency = self.analyze(-jacobian / self.radius**2)
        # Closed sphere: the global integral of a vorticity flux divergence vanishes.
        tendency[0, 0] = 0
        return tendency

    def step(self, vorticity, dt):
        """Advance one classical fourth-order Runge–Kutta step of dt seconds."""
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("time step must be positive and finite")
        state = self._spectrum(vorticity)
        first = self.tendency(state)
        second = self.tendency(state + 0.5 * dt * first)
        third = self.tendency(state + 0.5 * dt * second)
        fourth = self.tendency(state + dt * third)
        return state + (dt / 6) * (first + 2 * second + 2 * third + fourth)

    def area_mean(self, field):
        """Quadrature mean over the whole sphere (longitude and mu = sin latitude)."""
        field = np.asarray(field)
        if field.shape != (self.nlat, self.nlon):
            raise ValueError(f"expected grid shape {(self.nlat, self.nlon)}")
        return float(0.5 * np.dot(self.weights, np.mean(field, axis=1)))

    def diagnostics(self, vorticity):
        """Mean kinetic energy, absolute enstrophy, relative circulation density, peak wind."""
        zeta = self.synthesize(vorticity)
        absolute = zeta + 2 * self.rotation * self.mu[:, None]
        east, north = self.winds(vorticity)
        speed_squared = east**2 + north**2
        return {
            "mean_kinetic_energy": 0.5 * self.area_mean(speed_squared),
            "absolute_enstrophy": 0.5 * self.area_mean(absolute**2),
            "mean_vorticity": self.area_mean(zeta),
            "max_wind": float(np.sqrt(np.max(speed_squared))),
        }

    def rossby_wave(self, degree=4, order=3, amplitude=1e-5, time=0.0):
        """Exact single-harmonic Rossby–Haurwitz vorticity state, zero background wind.

        Amplitude is the signed peak at a latitude extremum on the initial grid (s^-1).
        The wave travels westwards at angular speed -2 Omega / [l(l+1)] (rad/s).
        """
        if not isinstance(degree, Integral) or not isinstance(order, Integral):
            raise ValueError("degree and order must be integers")
        if not (1 <= degree <= self.truncation and 0 <= order <= degree):
            raise ValueError("mode requires 1 <= degree <= truncation and 0 <= order <= degree")
        if not np.isfinite(amplitude) or not np.isfinite(time):
            raise ValueError("amplitude and time must be finite")
        maximum = np.max(np.abs(self._basis[order, :, degree]))
        factor = 1 if order == 0 else 2
        phase_speed = -2 * self.rotation / (degree * (degree + 1))
        state = np.zeros(self.shape, dtype=complex)
        state[order, degree] = amplitude * np.exp(-1j * order * phase_speed * time) / (factor * maximum)
        return state
