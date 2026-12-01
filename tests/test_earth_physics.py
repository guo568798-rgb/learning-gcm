import unittest

import numpy as np

from learning_gcm.dynamics import SpectralGrid
from learning_gcm.ocean import CP, DEPTH, RHO, advance_ocean, density_anomaly
from learning_gcm.physics import CP_AIR, G, LV, column_physics, horizontal_diffusion, moist_adjustment, radiation
from learning_gcm.surface import (
    BUCKET_CAPACITY, DEEP_CAPACITY, FRESH_FREEZE, LATENT_FUSION, OCEAN_FREEZE,
    SOIL_CAPACITY, SurfaceFluxes, initialize_surface, step_surface,
)


class EarthPhysicsTests(unittest.TestCase):
    def setUp(self):
        self.grid = SpectralGrid(5)
        self.shape = self.grid.nlat, self.grid.nlon
        self.zero = np.zeros(self.shape)
        self.edges = np.linspace(0, 1, 4)
        self.ps = (100_000 + 1000 * np.sin(self.grid.latitude[:, None])) + self.zero
        self.mass = np.diff(self.edges)[:, None, None] * self.ps / G

    def layers(self, values):
        return np.asarray(values, dtype=float)[:, None, None] + self.zero

    def average(self, field):
        return np.sum(field * self.grid.weights[:, None]) / (2 * self.grid.nlon)

    def flux(self, heat=0, rain=0):
        return SurfaceFluxes(self.zero + heat, self.zero + rain, self.zero, self.zero, self.zero, self.zero)

    def surface_energy(self, s):
        soil = (SOIL_CAPACITY * (s.soil_temperature - FRESH_FREEZE)
                + DEEP_CAPACITY * (s.deep_soil_temperature - FRESH_FREEZE) - LATENT_FUSION * s.land_ice)
        sea = (RHO * CP * np.sum(DEPTH[:, None, None] * (s.ocean_temperature - OCEAN_FREEZE), axis=0)
               - LATENT_FUSION * s.sea_ice)
        return self.average(np.where(s.land_mask, soil, sea))

    def test_radiation_closes_and_co2_reduces_outgoing_nighttime_flux(self):
        t = self.layers([215, 255, 285])
        q = self.layers([0.0001, 0.001, 0.006])
        p = self.layers([1/6, 0.5, 5/6]) * self.ps
        args = t, q, p, self.edges, self.zero + 291, self.zero + 0.2
        for light in (0, 500):
            layer, skin, top = radiation(*args, self.zero + light, 280)
            np.testing.assert_allclose(layer.sum(axis=0) + skin, top, atol=1e-12)
        _, _, baseline = radiation(*args, self.zero, 280)
        _, _, high = radiation(*args, self.zero, 1120)
        self.assertTrue(np.all(high > baseline))

    def test_falling_condensate_evaporates_and_latent_heating_closes(self):
        initial_t = np.array([280., 290.])[:, None, None]
        initial_q = np.array([0.015, 0.003])[:, None, None]
        p = np.array([70_000., 90_000.])[:, None, None]
        mass = np.array([2000., 3000.])[:, None, None]
        t, q = initial_t.copy(), initial_q.copy()
        rain = moist_adjustment(t, q, p, mass)
        self.assertGreater(t[0, 0, 0], initial_t[0, 0, 0])
        self.assertLess(t[1, 0, 0], initial_t[1, 0, 0])
        np.testing.assert_allclose(CP_AIR * (t - initial_t) + LV * (q - initial_q), 0, atol=4e-11)
        np.testing.assert_allclose(((q - initial_q) * mass).sum(axis=0) + rain, 0, atol=1e-13)
        np.testing.assert_allclose(rain, 0, atol=1e-13)
        q = np.full_like(t, 0.02)
        self.assertGreater(moist_adjustment(initial_t.copy(), q, p, mass)[0, 0], 0)

    def test_diffusion_conserves_each_layer_and_damps_extrema(self):
        rng = np.random.default_rng(270)
        initial = rng.random(self.mass.shape)
        final = horizontal_diffusion(initial, self.mass, self.grid, 86400, diffusivity=5e7)
        for a, b, m in zip(initial, final, self.mass):
            self.assertAlmostEqual(self.average((a - b) * m), 0, delta=1e-11)
            self.assertGreater(b.min(), a.min())
            self.assertLess(b.max(), a.max())

    def test_atmosphere_surface_energy_water_and_momentum(self):
        surface = initialize_surface(self.grid)
        t, q = self.layers([225, 260, 280]), self.layers([0.0001, 0.001, 0.004])
        u, v = self.layers([1, 3, 7]), self.layers([-2, 0, 5])
        dt = 1800
        change = column_physics(t, q, u, v, self.ps, self.edges, surface, self.zero + 250, 280, dt, grid=self.grid)
        f = change.fluxes
        energy = np.sum(self.mass * (CP_AIR * change.temperature + LV * change.humidity), axis=0) / dt
        water = np.sum(self.mass * change.humidity, axis=0) / dt
        self.assertAlmostEqual(self.average(energy + f.surface_heat - f.toa_net), 0, delta=1e-8)
        self.assertAlmostEqual(self.average(water + f.precipitation - f.evaporation), 0, delta=1e-14)
        for wind_change, stress in ((change.east_wind, f.east_stress), (change.north_wind, f.north_stress)):
            self.assertAlmostEqual(self.average(np.sum(self.mass * wind_change, axis=0) / dt + stress), 0, delta=1e-12)
        after = step_surface(self.grid, surface, f, dt)
        self.assertAlmostEqual((self.surface_energy(after) - self.surface_energy(surface)) / dt,
                               self.average(f.surface_heat), delta=1e-7)

    def test_slab_freeze_melt_and_virtual_salt_cycle(self):
        state = initialize_surface(self.grid, self.zero.astype(bool), self.zero + OCEAN_FREEZE)
        state.ocean_temperature.fill(OCEAN_FREEZE)
        dt = 3600
        frozen = step_surface(self.grid, state, self.flux(-100), dt)
        np.testing.assert_allclose(frozen.sea_ice, 100 * dt / LATENT_FUSION)
        np.testing.assert_allclose(frozen.ocean_temperature[0], OCEAN_FREEZE)
        self.assertTrue(np.all(frozen.salinity[0] > state.salinity[0]))
        thawed = step_surface(self.grid, frozen, self.flux(100), dt)
        np.testing.assert_allclose(thawed.sea_ice, 0, atol=1e-7)
        np.testing.assert_allclose(np.sum(DEPTH[:, None, None] * (thawed.salinity - state.salinity), axis=0),
                                   0, atol=1e-10)
        self.assertAlmostEqual(self.surface_energy(thawed), self.surface_energy(state), delta=1e-4)

    def test_land_overflow_reaches_ocean_as_freshwater(self):
        state = initialize_surface(self.grid)
        land = state.land_mask
        state.soil_temperature[land] = state.deep_soil_temperature[land] = 285.0
        state.land_ice.fill(0)
        state.soil_water[land] = BUCKET_CAPACITY
        state.ocean_temperature.fill(280.0)
        after = step_surface(self.grid, state, self.flux(rain=land * 0.001), 1000)
        np.testing.assert_allclose(after.runoff[land], 1)
        np.testing.assert_allclose(after.soil_water[land], BUCKET_CAPACITY)
        ocean_fresh = -np.sum(DEPTH[:, None, None] * (after.salinity - state.salinity), axis=0) * RHO / 35
        self.assertAlmostEqual(self.average(ocean_fresh * ~land), self.average(land), delta=1e-10)

    def test_closed_three_dimensional_coastal_basin_conserves_both_tracers(self):
        state = initialize_surface(self.grid)
        wet = ~state.land_mask
        rng = np.random.default_rng(479)
        t = self.layers([287, 281, 275]) + rng.normal(0, 0.2, state.ocean_temperature.shape)
        s = self.layers([34.7, 35, 35.1]) + rng.normal(0, 0.02, t.shape)
        u0, v0 = (rng.normal(0, 0.2, t.shape) for _ in range(2))
        new_t, new_s, u, v = advance_ocean(self.grid, wet, t, s, u0, v0, self.zero + 0.1, self.zero, 1800)
        h = DEPTH[:, None, None]
        for old, new in ((t, new_t), (s, new_s)):
            integrated = np.sum(h * (new - old), axis=0)
            self.assertAlmostEqual(self.average(integrated * wet), 0, delta=1e-10)
            np.testing.assert_array_equal(new[:, ~wet], old[:, ~wet])
            self.assertGreater(np.max(abs(new[-1] - old[-1])), 1e-9)
        for wind in (u, v):
            np.testing.assert_allclose(np.sum(wind * h, axis=0), 0, atol=1e-12)
        flat = self.layers([35, 35, 35])
        _, s2, _, _ = advance_ocean(self.grid, wet, t, flat, u0, v0, self.zero, self.zero, 1800)
        np.testing.assert_allclose(s2, flat, atol=1e-13)
        self.assertTrue(np.all(np.diff(density_anomaly(new_t, new_s), axis=0)[:, wet] >= -1e-12))


if __name__ == "__main__":
    unittest.main()
