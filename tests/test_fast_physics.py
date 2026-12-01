import unittest

import numpy as np

from learning_gcm.climate import ClimateModel
from learning_gcm.physics import column_physics
from learning_gcm.surface import step_surface

try:
    from learning_gcm.fast_climate import COLUMNS, integrate
    from learning_gcm.fast_primitive import prepare
    from learning_gcm.fast_surface import column, pack_surface, surface_geometry, surface_step
except ModuleNotFoundError as error:
    if error.name != "numba":
        raise
    column = None


@unittest.skipIf(column is None, "optional numba backend is unavailable")
class CompiledColumnTests(unittest.TestCase):
    def test_coupled_trajectory_and_flux_diagnostics_match_numpy(self):
        for truncation, dt in ((1, 7200), (2, 3600)):
            with self.subTest(truncation=truncation):
                self.compare_coupled_trajectory(truncation, dt)

    def compare_coupled_trajectory(self, truncation, dt):
        from learning_gcm.ocean import DEPTH
        from learning_gcm.solar import insolation

        model = ClimateModel(truncation, 3, dt, start="1850-01-01", co2=284.3, daily_mean=True)
        initial = state = model.initial()
        wet = ~initial.surface.land_mask
        wet_area = model.grid.area_mean(wet)
        ppm = np.linspace(284.3, 500, 36)
        suns, records = [], []
        for concentration in ppm:
            mid = model.clock.date((state.steps + 0.5) * model.dt)
            suns.append(insolation(model.grid.latitude, model.grid.longitude, mid, daily_mean=True).ravel())
            state, diag = model.advance(state, co2=concentration)
            diag["lowest_air_temperature_K"] = model.grid.area_mean(model.core.fields(state.atmosphere)["temperature"][-1])
            ocean = np.average(state.surface.ocean_temperature, weights=DEPTH, axis=0)
            diag["ocean_temperature_K"] = model.grid.area_mean(ocean * wet) / wet_area
            records.append([diag[key] for key in COLUMNS])
        fast_atm, fast_surf, fast_mean, air_mean, grid_mean = integrate(initial.atmosphere, pack_surface(initial.surface),
                                                  prepare(model.core, model.dt), model.core.interfaces,
                                                  *surface_geometry(model.grid), np.stack(suns), ppm, model.dt)
        np.testing.assert_allclose(fast_atm, state.atmosphere, atol=2e-10, rtol=1e-12)
        np.testing.assert_allclose(fast_surf, pack_surface(state.surface), atol=2e-10, rtol=1e-12)
        np.testing.assert_allclose(fast_mean, np.mean(records, axis=0), atol=1e-10, rtol=1e-12)
        self.assertAlmostEqual(model.grid.area_mean(model.core._synthesize(air_mean)[-1]), fast_mean[5], places=10)
        for row, diagnostic in ((0, 1), (4, 2), (5, 3)):
            self.assertAlmostEqual(model.grid.area_mean(grid_mean[row].reshape(model.core.grid_shape)),
                                   fast_mean[diagnostic], places=10)

    def test_compiled_air_and_surface_match_reference_on_two_grids(self):
        for truncation in (1, 2):
            m = ClimateModel(truncation, 3, 1800)
            state = m.initial()
            core, grid, s = m.core, m.grid, state.surface
            f = core.fields(state.atmosphere)
            rng = np.random.default_rng(906)
            t, q = f["temperature"], f["humidity"]
            # Add supersaturated columns, wind and shear to the reference state.
            q *= 2.0 + rng.random(q.shape)
            u, v = (rng.normal(0, 5, q.shape) for _ in range(2))
            s.east_current[:] = rng.normal(0, 0.3, s.east_current.shape)
            s.north_current[:] = rng.normal(0, 0.3, s.north_current.shape)
            solar = rng.random(core.grid_shape) * 800
            wet = ~s.land_mask
            icecell = np.argwhere(wet)[0]
            j = tuple(icecell)
            s.ocean_temperature[(0, *j)] = 271.35
            s.sea_ice[j] = 140
            packed = pack_surface(s)
            air = column_physics(t, q, u, v, f["surface_pressure"], core.interfaces, s, solar, 310, m.dt)
            flat = [a.reshape(3, -1) for a in (t, q, u, v)]
            du, dv, dt, dq, flux = column(*flat, f["surface_pressure"].ravel(), core.interfaces,
                                          packed, solar.ravel(), 310.0, m.dt)
            for got, want in zip((du, dv, dt, dq), (air.east_wind, air.north_wind, air.temperature, air.humidity)):
                np.testing.assert_allclose(got, want.reshape(3, -1), atol=2e-12, rtol=1e-12)
            for got, want in zip(flux, vars(air.fluxes).values()):
                np.testing.assert_allclose(got, want.ravel(), atol=2e-11, rtol=1e-12)
            updated = surface_step(packed, flux, *surface_geometry(grid), m.dt)
            reference = pack_surface(step_surface(grid, s, air.fluxes, m.dt))
            np.testing.assert_allclose(updated, reference, atol=1e-9, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
