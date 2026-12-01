from datetime import datetime, timedelta
import json
from pathlib import Path
import unittest

import numpy as np

from learning_gcm.experiment_data import CASES
from learning_gcm.near_surface import neutral_air_temperature
from learning_gcm.physics import CP_AIR, G, RD


class SurfaceLayerTests(unittest.TestCase):
    def test_diagnostic_reaches_surface_and_lowest_model_level(self):
        skin, air, sigma = 284., 279., 0.94
        z = -RD * air / G * np.log(sigma)
        self.assertEqual(neutral_air_temperature(skin, air, sigma, 0.01, 0), skin)
        self.assertAlmostEqual(neutral_air_temperature(skin, air, sigma, 0.01, z), air, places=12)
        with self.assertRaises(ValueError):
            neutral_air_temperature(skin, air, sigma, 0.01, z+1)

    def test_constant_potential_temperature_and_inverse_lapse(self):
        theta, sigma = 290., 0.93
        air = theta * sigma**(RD / CP_AIR)
        two = neutral_air_temperature(theta, air, sigma, np.array([0.0001, 0.001, 0.01]))
        predicted = theta * np.exp(-G * 2 / (CP_AIR * air))
        np.testing.assert_allclose(two, predicted, rtol=0, atol=1e-12)
        self.assertTrue(np.all(two < theta))

    def test_stable_and_unstable_surface_layers_stay_bounded_in_potential_temperature(self):
        skins, air, sigma = np.array([270., 300.]), np.array([285., 285.]), 0.935
        result = neutral_air_temperature(skins, air, sigma, np.array([0.01, 0.0001]), 2)
        theta2 = result * np.exp(G * 2 / (CP_AIR * air))
        low = air / sigma**(RD/CP_AIR)
        self.assertTrue(np.all(theta2 > np.minimum(skins, low)))
        self.assertTrue(np.all(theta2 < np.maximum(skins, low)))
        self.assertTrue(np.all(abs(result - skins) > 1))
        with self.assertRaises(ValueError):
            neutral_air_temperature(290., 282., sigma, 0)

    def test_all_archived_cases_have_eleven_common_mask_scores_at_exact_valid_times(self):
        directory = Path(__file__).resolve().parents[1] / "docs" / "experiments"
        self.assertEqual({p.stem for p in directory.glob("near-surface-*.json")},
                         {"near-surface-"+case for case in CASES})
        for case, start in CASES.items():
            with self.subTest(case=case):
                data = json.loads((directory / ("near-surface-"+case+".json")).read_text(encoding="utf-8"))
                direct = json.loads((directory / ("forecast-"+case+".json")).read_text(encoding="utf-8"))
                nudged = json.loads((directory / ("forecast-nudged-"+case+".json")).read_text(encoding="utf-8"))
                self.assertEqual(data["case"], case)
                self.assertEqual(data["start_utc"], start)
                self.assertEqual(data["variable"], "air_temperature_at_2m")
                self.assertEqual(data["units"], "K")
                self.assertEqual(data["verification_mask"], "intersection_of_direct_nudged_verifying_analysis_and_initial_analysis")
                self.assertEqual(data["forecast_input_sha256"], direct["input_npz_sha256"])
                self.assertEqual(data["spinup_input_sha256"], nudged["spinup_npz_sha256"])
                self.assertTrue(any(key.startswith("2m_temperature/") for key in data["source_chunk_sha256"]))
                rows = data["daily_verification"]
                self.assertEqual([r["lead_hours"] for r in rows], list(range(0, 241, 24)))
                self.assertEqual(rows[0]["persistence_rmse_K"], 0)
                for i, row in enumerate(rows):
                    moment = datetime.fromisoformat(start) + timedelta(hours=row["lead_hours"])
                    self.assertEqual(row["valid_utc"], moment.isoformat(timespec="hours"))
                    self.assertEqual(row["valid_utc"], direct["daily_verification"][i]["valid_utc"])
                    self.assertEqual(row["valid_utc"], nudged["daily_verification"][i]["valid_utc"])
                    self.assertEqual(row["grid_cells"], 32*64)
                    self.assertAlmostEqual(row["fraction_of_globe"], 1, places=12)
                    scores = [row[k] for k in ("direct_rmse_K", "nudged_rmse_K", "persistence_rmse_K")]
                    self.assertTrue(np.isfinite(scores).all() and min(scores) >= 0)
                    self.assertGreater(row["direct_rmse_K"], 0)
                    if i:
                        self.assertGreater(row["persistence_rmse_K"], 0)


if __name__ == "__main__":
    unittest.main()
