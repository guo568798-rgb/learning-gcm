import unittest

import numpy as np

from tools.prepare_precipitation import temporal_mean


class DryFractionTest(unittest.TestCase):
    def test_average_uses_all_finite_hours_days_and_discards_storage_padding(self):
        # Two hours, three real days plus a padded fourth day, two longitudes.
        samples = np.array([[[.1, np.nan], [.2, np.nan], [.3, .5], [.99, .99]],
                            [[.4, np.nan], [.5, np.nan], [.6, .9], [.99, .99]]])[..., None]
        class Archive:
            def chunk(self, _, hour_block, day_block, *spatial):
                return samples[:, 2 * day_block:2 * day_block + 2]
        result = temporal_mean(Archive(), width=2, days=3, hours=2, workers=2)
        np.testing.assert_allclose(result, [[.35, .7]])
        samples[1, 0, 0, 0] = 1.01
        with self.assertRaisesRegex(ValueError, "outside"):
            temporal_mean(Archive(), width=2, days=3, hours=2, workers=1)
