import unittest

import numpy as np

from learning_gcm.primitive import PrimitiveCore


class PrimitiveTests(unittest.TestCase):
    def test_resting_stratified_column(self):
        core = PrimitiveCore()
        state = core.initial_state()
        initial = core.fields(state)
        old = None
        for _ in range(96):
            state, old = core.step(state, old, 900)
        fields = core.fields(state)
        np.testing.assert_allclose(fields["temperature"], initial["temperature"], atol=2e-10)
        self.assertLess(core.diagnostics(state)["max_wind_m_s"], 1e-9)

    def test_wind_vector_transform_with_solid_rotation(self):
        core = PrimitiveCore()
        expected = 1e-5*core.grid.radius*np.cos(core.grid.latitude[:, None])
        state = core.from_fields(expected, 0, 270, 0, 1e5)
        field = core.fields(state)
        np.testing.assert_allclose(field["u"], np.broadcast_to(expected, field["u"].shape), atol=2e-11)
        np.testing.assert_allclose(field["v"], 0, atol=1e-13)
        np.testing.assert_allclose(state[core.d], 0, atol=1e-19)

    def test_rotating_3d_integration_conserves_mass_and_water(self):
        core = PrimitiveCore()
        lat = core.grid.latitude[:, None]
        lon = core.grid.longitude[None, :]
        wave = np.cos(lat)*np.cos(lon)
        q = 0.005 + 0.001*wave*core.sigma[:, None, None]
        state = core.from_fields(10*np.cos(lat), 2*wave, 250, q, 1e5+200*wave)
        old = None
        initial = core.diagnostics(state)
        for _ in range(240):
            state, old = core.step(state, old, 900)
        final = core.diagnostics(state)
        self.assertAlmostEqual(initial["mean_surface_pressure_pa"], final["mean_surface_pressure_pa"], places=6)
        self.assertAlmostEqual(initial["mean_water_column_kg_m2"], final["mean_water_column_kg_m2"], places=9)
        self.assertGreater(np.ptp(core.fields(state)["temperature"]), 1)
        self.assertGreater(core.fields(state)["humidity"].min(), 0)

    def test_gravity_mode_phase_error_converges_at_second_order(self):
        c = PrimitiveCore(levels=1, rotation=0, filter_strength=0, dissipation_days=np.inf)
        perturbation = 1e-6 * (3*c.grid.mu[:, None]**2-1)/2
        start = c.from_fields(0, 0, 270*(1+c.rd/c.cp*perturbation), 0, 1e5*(1+perturbation))
        frequency = np.sqrt(6*c.rd*270*(1+c.rd/c.cp*np.log(2)))/c.grid.radius
        end = 21600
        errors = []
        for dt in (1800, 900, 450):
            state, old = start.copy(), None
            for _ in range(end//dt):
                state, old = c.step(state, old, dt)
            measured = (state[-1, 0, 2]/start[-1, 0, 2]).real
            errors.append(abs(measured - np.cos(frequency*end)))
        self.assertLess(errors[-1], 0.0015)
        self.assertGreater(min(np.array(errors[:-1])/errors[1:]), 3.8)

    def test_orography_accelerates_air_downhill(self):
        flat = PrimitiveCore()
        mountain = 500*np.cos(flat.grid.latitude[:, None])*np.cos(flat.grid.longitude)
        core = PrimitiveCore(surface_geopotential=mountain)
        rate = core.tendency(core.initial_state())
        # Geopotential -gradient has a positive divergence at the summit.
        divergence = core._synthesize(rate[core.d])
        np.testing.assert_allclose(divergence[0], 2*mountain/core.grid.radius**2, atol=1e-19)

    def test_scale_selective_damping_and_time_filter(self):
        core = PrimitiveCore(levels=1, rotation=0, dissipation_days=2)
        water = np.zeros(core.grid.shape, complex)
        water[0, 0], water[1, 1], water[3, 5] = np.sqrt(2)*0.005, 0.0003j, 0.0002
        state = core.from_fields(0, 0, 270, core._synthesize(water), 1e5)
        older = None
        for _ in range(48):
            advanced, filtered = core.step(state, older, 1800)
            if older is not None:
                expected = state + 0.5*core.filter_strength*(older - 2*state + advanced)
                np.testing.assert_allclose(filtered, expected, atol=1e-15)
            state, older = advanced, filtered
        q = state[core.w][0]
        self.assertAlmostEqual(abs(q[1, 1]/water[1, 1]), 1)
        self.assertAlmostEqual(abs(q[3, 5]/water[3, 5]), np.exp(-0.5), delta=5e-5)

    def test_physics_increments_apply_once_and_preserve_surface_pressure(self):
        core = PrimitiveCore()
        state = core.initial_state()
        changed = core.apply_physics(state, {"temperature": 1.5, "humidity": 0.003})
        before, after = core.fields(state), core.fields(changed)
        np.testing.assert_allclose(after["temperature"]-before["temperature"], 1.5, atol=1e-10)
        np.testing.assert_allclose(after["humidity"], 0.003, atol=1e-12)
        np.testing.assert_array_equal(after["surface_pressure"], before["surface_pressure"])


if __name__ == "__main__":
    unittest.main()
