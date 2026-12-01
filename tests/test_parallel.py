import unittest

import numpy as np

from learning_gcm.parallel import compare, latitude_layout


class LatitudeLayoutTests(unittest.TestCase):
    def test_unequal_bands_cover_the_sphere_once(self):
        counts, offsets = latitude_layout(8, 3)
        np.testing.assert_array_equal(counts, [3, 3, 2])
        np.testing.assert_array_equal(offsets, [0, 3, 6])
        with self.assertRaises(ValueError):
            latitude_layout(8, 9)

    def test_multirank_full_model(self):
        try:
            from mpi4py import MPI
        except (ImportError, RuntimeError):
            self.skipTest("MPI runtime unavailable")
        if MPI.COMM_WORLD.size < 2:
            self.skipTest("start this test with mpiexec -n 2 or -n 3")
        report = compare(truncation=5, levels=3, steps=24, dt=600)
        # Broadcast the verdict so every participating process sees a failure.
        report = MPI.COMM_WORLD.bcast(report, root=0)
        self.assertTrue(report["passed"], str(report))
        self.assertEqual(sum(report["latitude_counts"]), 8)
        self.assertEqual(sum(report["spectral_mode_counts"]), 21)


if __name__ == "__main__":
    unittest.main()
