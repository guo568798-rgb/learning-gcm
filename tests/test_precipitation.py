import json
from pathlib import Path
import unittest

import numpy as np

from learning_gcm.climate import ClimateModel
from learning_gcm.dynamics import SpectralGrid
from learning_gcm.experiment_data import CASES
from learning_gcm.precipitation import categories, penalty_matrix, score_day
from tools.forecast_precipitation import verify


class PrecipitationTests(unittest.TestCase):
    def test_categories_and_hand_calculated_cost(self):
        np.testing.assert_array_equal(categories(np.array([0, .249, .25, .999, 1.]), 1), [0, 0, 1, 1, 2])
        p = 0.4
        expected = np.array([[0, 5/6, 10/3], [5/4, 0, 5/2], [15/8, 5/8, 0]])
        np.testing.assert_allclose(penalty_matrix(p), expected)
        # A fixed category predicts no information if observations have their climatological frequencies.
        np.testing.assert_allclose(expected @ [p, 2*(1-p)/3, (1-p)/3], np.ones(3))

    def test_common_mask_and_area_weights(self):
        truth = np.array([[0., 1., 3.], [0., 1., 3.]])
        p1 = np.array([[.4, .10, .85], [.4, .4, .4]])
        forecast = truth.copy()
        forecast[0, 0] = 3.
        forecast[1, 1] = np.nan
        result = score_day({"direct": forecast, "nudged": truth}, truth, np.full_like(truth, 2.),
                           p1, np.array([1., 2.]))
        self.assertEqual(result["grid_cells"], 3)
        self.assertAlmostEqual(result["fraction_of_globe"], 5/9)
        self.assertAlmostEqual(result["direct"]["seeps"], (15/8)/5)
        self.assertEqual(result["nudged"]["seeps"], 0)
        for key in ("direct", "nudged"):
            self.assertEqual(np.sum(result[key]["category_counts"]), 3)

    def test_step_flux_is_the_source_of_the_scalar_diagnostic(self):
        model = ClimateModel(truncation=3)
        initial = model.initial()
        plain, scalar = model.advance(initial)
        with_flux, details = model.advance(initial, grid_precipitation=True)
        np.testing.assert_array_equal(plain.atmosphere, with_flux.atmosphere)
        self.assertNotIn("precipitation_kg_m2_s", scalar)
        self.assertAlmostEqual(86400*model.grid.area_mean(details["precipitation_kg_m2_s"]),
                               scalar["precipitation_mm_day"])

    def test_persistence_always_uses_observed_day_before_issue(self):
        case = "winter2020"
        grid = SpectralGrid(21)
        leads = np.arange(0, 241, 6)
        daily = np.full((len(leads), grid.nlat, grid.nlon), 3.)
        daily[0] = 0.  # Dry before issue, heavy rain every verifying day afterwards.
        bundle = dict(case=case, truncation=21, start_utc=CASES[case], lead_hours=leads,
                      valid_utc=np.datetime64(CASES[case], "h")+leads.astype("timedelta64[h]"),
                      latitude=np.rad2deg(grid.latitude), longitude=np.rad2deg(grid.longitude),
                      precip24_mm=daily, wet_threshold_mm=np.full_like(daily, 2.),
                      dry_fraction=np.full((grid.nlat, grid.nlon), .4))
        score = verify(case, bundle, daily[4::4], daily[4::4])
        for row in score["daily_verification"]:
            self.assertEqual(row["direct"]["seeps"], 0)
            self.assertAlmostEqual(row["persistence"]["seeps"], 10/3)
            self.assertAlmostEqual(row["persistence"]["rmse_mm"], 3.)

    def test_released_forecasts_use_one_mask_and_persistence_source(self):
        archive = Path(__file__).resolve().parents[1]/"docs"/"experiments"
        self.assertEqual({p.stem.removeprefix("precipitation-") for p in archive.glob("precipitation-*.json")},
                         set(CASES))
        for case, date in CASES.items():
            data = json.loads((archive/f"precipitation-{case}.json").read_text(encoding="utf-8"))
            start = np.datetime64(date, "h")
            self.assertEqual(data["case"], case)
            self.assertEqual(data["persistence_window_utc"], [str(start-np.timedelta64(24, "h")), str(start)])
            self.assertEqual(len(data["persistence_amount_sha256_f64le"]), 64)
            self.assertEqual(set(data["input_sha256"]), {"initialization", "spinup", "rain_and_climatology"})
            self.assertEqual(data["parameters"]["steps_per_accumulation"], 72)
            rows = data["daily_verification"]
            self.assertEqual([x["lead_hours"] for x in rows], list(range(24, 241, 24)))
            for row in rows:
                self.assertEqual(np.datetime64(row["valid_utc"], "h"), start+np.timedelta64(row["lead_hours"], "h"))
                self.assertTrue(0 < row["fraction_of_globe"] <= 1)
                counts = []
                for method in ("direct", "nudged", "persistence"):
                    stats = row[method]
                    for metric in ("seeps", "rmse_mm", "mean_mm"):
                        self.assertTrue(np.isfinite(stats[metric]) and stats[metric] >= 0)
                    table = np.array(stats["category_counts"])
                    self.assertEqual(table.shape, (3,3))
                    self.assertTrue((table >= 0).all())
                    self.assertEqual(table.sum(), row["grid_cells"])
                    counts.append(table.sum(axis=0))
                np.testing.assert_array_equal(counts[0], counts[1])
                np.testing.assert_array_equal(counts[1], counts[2])


if __name__ == "__main__":
    unittest.main()
