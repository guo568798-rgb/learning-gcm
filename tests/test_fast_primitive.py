import unittest

import numpy as np

from learning_gcm.parallel import wave_state
from learning_gcm.primitive import PrimitiveCore


class DensePrimitiveTests(unittest.TestCase):
    def test_t1_t2_split_trajectory_matches_numpy(self):
        try:
            from learning_gcm.fast_primitive import apply_physics, dry_step, prepare
        except ModuleNotFoundError as exc:
            if exc.name == "numba":
                self.skipTest("the accelerated backend requires optional numba")
            raise
        for truncation in (1, 2):
            with self.subTest(truncation=truncation):
                grid = PrimitiveCore(truncation).grid
                terrain = 40*np.cos(grid.latitude[:,None])*np.cos(grid.longitude)
                core = PrimitiveCore(truncation, surface_geopotential=terrain)
                dt = 1800.0
                coeffs = prepare(core, dt)
                fast = standard = wave_state(core)
                for _ in range(6):
                    dry, u, v, temp, q, ps = dry_step(fast, coeffs, dt)
                    regular, _ = core.step(standard, None, dt)
                    expected = core.fields(regular)
                    for key, values in zip(("u", "v", "temperature", "humidity", "surface_pressure"),
                                           (u, v, temp, q, ps)):
                        np.testing.assert_allclose(values, expected[key].reshape(values.shape),
                                                   rtol=1e-11, atol=2e-10)
                    increments = [-0.01*u, -0.01*v, 0.001*(260-temp), -0.015*q]
                    fast = apply_physics(dry, *increments, coeffs)
                    gridded = {key: a.reshape(expected[key].shape) for key, a in
                               zip(("u", "v", "temperature", "humidity"), increments)}
                    standard = core.apply_physics(regular, gridded)
                np.testing.assert_allclose(fast, standard, rtol=1e-11, atol=8e-11)


if __name__ == "__main__":
    unittest.main()
