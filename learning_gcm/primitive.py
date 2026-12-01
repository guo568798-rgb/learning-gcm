"""Hydrostatic primitive equations on a Gaussian sphere with finite-volume sigma layers.

All physical fields use SI units. The spectral state is packed as zeta[L], div[L],
T[L], ps*q/p0[L], ps/p0. Levels run downward. Surface pressure determines the
mass of every layer, so both mass and water are transported in flux form.
"""

import numpy as np

from .dynamics import SpectralGrid


class PrimitiveCore:
    rd = 287.0
    cp = 1004.0
    gravity = 9.80665
    reference_pressure = 100000.0
    reference_temperature = 270.0

    def __init__(self, truncation=5, levels=3, rotation=7.292115e-5,
                 filter_strength=0.06, dissipation_days=2.0, surface_geopotential=0.0):
        self.grid = SpectralGrid(truncation=truncation, rotation=rotation)
        if not isinstance(levels, (int, np.integer)) or levels < 1:
            raise ValueError("levels must be a positive integer")
        if not np.isfinite(filter_strength) or not 0 <= filter_strength < 1:
            raise ValueError("Robert–Asselin filter strength must be in [0,1)")
        if np.isnan(dissipation_days) or dissipation_days <= 0:
            raise ValueError("dissipation_days must be positive (infinity switches it off)")
        self.filter_strength = float(filter_strength)
        self.levels = levels
        self.interfaces = np.linspace(0, 1, levels + 1)
        self.ds = np.diff(self.interfaces)
        self.sigma = 0.5 * (self.interfaces[1:] + self.interfaces[:-1])
        self.z = slice(0, levels)
        self.d = slice(levels, 2*levels)
        self.t = slice(2*levels, 3*levels)
        self.w = slice(3*levels, 4*levels)
        self.state_shape = (4*levels + 1, *self.grid.shape)
        self.grid_shape = (self.grid.nlat, self.grid.nlon)
        self._cos = np.cos(self.grid.latitude[:, None])
        self._f = 2 * rotation * self.grid.mu[:, None]
        self._weighted_derivative = self.grid._basis_dmu * self.grid.weights[None, :, None]
        self._degrees = np.arange(truncation + 1)
        self._k2 = self._degrees * (self._degrees + 1) / self.grid.radius**2
        self._hydro = np.zeros((levels, levels))
        for k in range(levels):
            self._hydro[k, k] = np.log(self.interfaces[k+1] / self.sigma[k])
            for j in range(k+1, levels):
                self._hydro[k, j] = np.log(self.interfaces[j+1] / self.interfaces[j])
        self.surface_geopotential = np.broadcast_to(surface_geopotential, self.grid_shape).copy()
        if not np.isfinite(self.surface_geopotential).all():
            raise ValueError("surface geopotential must be finite")
        self._topography = self._analyze(self.surface_geopotential)
        self._waves = self._linear_wave_operator()
        self._implicit = self._waves.copy()
        # Eighth-order scale-selective damping; preserve solid rotation (degree one).
        rate = (self._k2 / self._k2[-1])**4 / (86400 * dissipation_days)
        rate[:2] = 0
        self._implicit -= rate[:, None, None] * np.eye(self.state_shape[0])
        self._solve_cache = {}

    def _analyze(self, values):
        fourier = np.fft.rfft(values, axis=-1, norm="forward")[..., :self.grid.truncation+1]
        return np.einsum("myl,...ym->...ml", self.grid._weighted_basis, fourier)

    def _synthesize(self, spectrum, basis=None):
        basis = self.grid._basis if basis is None else basis
        coeff = np.einsum("myl,...ml->...ym", basis, spectrum)
        return np.fft.irfft(coeff, n=self.grid.nlon, axis=-1, norm="forward")

    def _gradient(self, spectrum):
        east = self._synthesize(self.grid._im * spectrum) / (self.grid.radius * self._cos)
        north = self._synthesize(spectrum, self.grid._basis_dmu) * self._cos / self.grid.radius
        return east, north

    def _divergence(self, u, v):
        # Gaussian weak derivative: integrate meridional flux by parts, no pole flux.
        zonal = np.fft.rfft(u/self._cos, axis=-1, norm="forward")[..., :self.grid.truncation+1]
        merid = np.fft.rfft(v*self._cos, axis=-1, norm="forward")[..., :self.grid.truncation+1]
        return (self.grid._im * np.einsum("myl,...ym->...ml", self.grid._weighted_basis, zonal)
                - np.einsum("myl,...ym->...ml", self._weighted_derivative, merid)) / self.grid.radius

    def _wind(self, state):
        psi_x, psi_y = self._gradient(state[self.z] * self.grid._inverse_laplacian)
        chi_x, chi_y = self._gradient(state[self.d] * self.grid._inverse_laplacian)
        return chi_x - psi_y, chi_y + psi_x

    def _positive_water(self, spectrum):
        """Scale horizontal departures about each layer mean if truncation undershoots zero."""
        lower = self._synthesize(spectrum).min(axis=(-2, -1))
        mean = spectrum[:, 0, 0].real / np.sqrt(2.0)
        if np.any(mean < -1e-13):
            raise ValueError("negative global layer water; reduce the time step or moisture sink")
        limited = lower < 0
        if np.any(limited):
            avg = np.maximum(mean[limited], 0.0)
            fraction = avg / np.maximum(avg - lower[limited], np.finfo(float).tiny)
            spectrum[limited] *= fraction[:, None, None]
            spectrum[limited, 0, 0] = np.sqrt(2.0) * avg

    def from_fields(self, u, v, temperature, humidity, surface_pressure):
        """Construct a resolved initial state from winds, T, specific humidity and ps."""
        shape = (self.levels, *self.grid_shape)
        u, v, temp, q = [np.broadcast_to(x, shape) for x in (u, v, temperature, humidity)]
        ps = np.broadcast_to(surface_pressure, self.grid_shape)
        if not all(np.isfinite(x).all() for x in (u, v, temp, q, ps)):
            raise ValueError("initial fields must be finite")
        if ps.min() <= 0 or temp.min() <= 0 or q.min() < 0:
            raise ValueError("initial conditions require positive ps and T, nonnegative humidity")
        state = np.zeros(self.state_shape, dtype=complex)
        p = ps / self.reference_pressure
        state[self.z] = self._divergence(v, -u)
        state[self.d] = self._divergence(u, v)
        state[self.t] = self._analyze(temp)
        state[self.w] = self._analyze(p * q)
        state[-1] = self._analyze(p)
        self._positive_water(state[self.w])
        if self._synthesize(state[-1]).min() <= 0:
            raise ValueError("spectral projection produced nonpositive surface pressure")
        return state

    def initial_state(self):
        temp = 215.0 + 74.0 * self.sigma[:, None, None]**0.8
        return self.from_fields(0, 0, temp, 0, self.reference_pressure)

    def fields(self, state):
        if state.shape != self.state_shape:
            raise ValueError("incompatible spectral state shape")
        u, v = self._wind(state)
        p = self._synthesize(state[-1])
        if p.min() <= 0 or not np.isfinite(p).all():
            raise ValueError("invalid surface pressure; reduce the time step")
        return {"u": u, "v": v, "temperature": self._synthesize(state[self.t]),
                "humidity": self._synthesize(state[self.w])/p,
                "surface_pressure": p*self.reference_pressure}

    def _linear_wave_operator(self):
        n = self.levels
        matrix = np.zeros((len(self._k2), self.state_shape[0], self.state_shape[0]))
        t0 = self.reference_temperature
        matrix[:, self.d, self.t] = self._k2[:, None, None] * self.rd * self._hydro
        matrix[:, self.d, -1] = self._k2[:, None] * self.rd * t0
        matrix[:, -1, self.d] = -self.ds
        # In a resting isothermal atmosphere omega/p is minus the divergence
        # integrated down from the top and divided by full-level sigma.
        integral = (np.tril(np.ones((n, n)), -1) + 0.5*np.eye(n)) * self.ds
        matrix[:, self.t, self.d] = -(self.rd/self.cp)*t0*integral/self.sigma[:, None]
        return matrix

    @staticmethod
    def _vertical_flux(mass_flux, field):
        interface_flux = np.zeros_like(mass_flux)
        interface_flux[1:-1] = mass_flux[1:-1] * 0.5*(field[:-1] + field[1:])
        return np.diff(interface_flux, axis=0)

    def _forcing(self, state, changes):
        answer = np.zeros_like(state)
        if not changes:
            return answer
        bad = changes.keys() - {"u", "v", "temperature", "humidity"}
        if bad:
            raise ValueError(f"unknown forcing fields: {bad}")
        shape = (self.levels, *self.grid_shape)
        if "u" in changes or "v" in changes:
            du = np.broadcast_to(changes.get("u", 0.0), shape)
            dv = np.broadcast_to(changes.get("v", 0.0), shape)
            answer[self.z] = self._divergence(dv, -du)
            answer[self.d] = self._divergence(du, dv)
        if "temperature" in changes:
            answer[self.t] = self._analyze(np.broadcast_to(changes["temperature"], shape))
        if "humidity" in changes:
            p = self._synthesize(state[-1])
            answer[self.w] = self._analyze(p * np.broadcast_to(changes["humidity"], shape))
        return answer

    def apply_physics(self, state, increments):
        """Apply finite increments: m/s, K and kg/kg; surface pressure is unchanged."""
        return self.add_resolved_increment(state, self._forcing(state, increments))

    def add_resolved_increment(self, state, increment):
        """Add a spectral increment, preserving nonnegative layer water on the grid."""
        updated = state + increment
        self._positive_water(updated[self.w])
        return updated

    def tendency(self, state, forcing=None):
        """Undamped, fully nonlinear grid/spectral primitive-equation tendencies."""
        fields = self.fields(state)
        u, v = fields["u"], fields["v"]
        temp, q = fields["temperature"], fields["humidity"]
        p = fields["surface_pressure"] / self.reference_pressure
        ds = self.ds[:, None, None]
        mass_div = self._divergence(p*u, p*v)
        dp_spec = -np.einsum("k,kml->ml", self.ds, mass_div)
        dp = self._synthesize(dp_spec)
        # G = (ps/p0) dot(sigma) on half-levels. Both boundaries are impermeable.
        mass_flux = np.zeros((self.levels + 1, *self.grid_shape))
        mass_flux[1:-1] = -np.cumsum(ds*(self._synthesize(mass_div) + dp), axis=0)[:-1]
        flux_difference = np.diff(mass_flux, axis=0)

        def vertical_advection(field):
            return (self._vertical_flux(mass_flux, field) - field*flux_difference) / (ds*p)

        px, py = self._gradient(state[-1])
        absolute = self._synthesize(state[self.z]) + self._f
        ax = absolute*v - self.rd*temp*px/p - vertical_advection(u)
        ay = -absolute*u - self.rd*temp*py/p - vertical_advection(v)
        phi = self._topography + self.rd*np.einsum("kj,jml->kml", self._hydro, state[self.t])
        bernoulli = phi + self._analyze(0.5*(u*u + v*v))
        tx, ty = self._gradient(state[self.t])
        omega_over_p = (dp + u*px + v*py
                        + 0.5*(mass_flux[:-1] + mass_flux[1:])/self.sigma[:, None, None])/p
        dtemp = (-u*tx - v*ty - vertical_advection(temp)
                 + (self.rd/self.cp)*temp*omega_over_p)
        output = self._forcing(state, forcing)
        output[self.z] += self._divergence(ay, -ax)
        output[self.d] += self._divergence(ax, ay) + self._k2*bernoulli
        output[self.t] += self._analyze(dtemp)
        output[self.w] -= self._divergence(p*q*u, p*q*v) + self._analyze(
            self._vertical_flux(mass_flux, q) / ds)
        output[-1] = dp_spec
        return output

    @staticmethod
    def _matvec(matrix, state):
        return np.einsum("lij,jml->iml", matrix, state)

    def _imex(self, current, base, span, forcing):
        if span not in self._solve_cache:
            lhs = np.eye(self.state_shape[0]) - 0.5*span*self._implicit
            if len(self._solve_cache) >= 4:
                self._solve_cache.clear()
            self._solve_cache[span] = np.linalg.inv(lhs)
        explicit = self.tendency(current, forcing) - self._matvec(self._waves, current)
        rhs = base + span * (explicit + 0.5*self._matvec(self._implicit, base))
        return self._matvec(self._solve_cache[span], rhs)

    def step(self, state, previous, dt, forcing=None):
        """Advance dynamics; return the new and filtered old states for the next call.

        previous=None uses a one-step predictor–corrector bootstrap. Otherwise
        linear waves and hyperdiffusion are centered across the two-step interval.
        """
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        if previous is None:
            half = self._imex(state, state, dt/2, forcing)
            updated = self._imex(half, state, dt, forcing)
            middle = state.copy()
        else:
            if previous.shape != state.shape:
                raise ValueError("incompatible previous state")
            updated = self._imex(state, previous, 2*dt, forcing)
            middle = state + 0.5*self.filter_strength*(previous - 2*state + updated)
            self._positive_water(middle[self.w])
        if not np.isfinite(updated).all() or self._synthesize(updated[-1]).min() <= 0:
            raise ValueError("unstable primitive step; reduce dt and inspect the initial state")
        self._positive_water(updated[self.w])
        return updated, middle

    def diagnostics(self, state):
        fields = self.fields(state)
        ps = fields["surface_pressure"]
        weight = self.ds[:, None, None]
        mean = self.grid.area_mean
        return {
            "mean_surface_pressure_pa": mean(ps),
            "mean_temperature_k": mean(ps*np.sum(weight*fields["temperature"], axis=0))/mean(ps),
            "mean_water_column_kg_m2": mean(ps*np.sum(weight*fields["humidity"], axis=0))/self.gravity,
            "max_wind_m_s": float(np.max(np.hypot(fields["u"], fields["v"]))),
        }
