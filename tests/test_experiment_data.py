import calendar
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from learning_gcm.dynamics import SpectralGrid
from learning_gcm.experiment_data import AreaRemap, annual_co2, paired_rmse, pressure_to_sigma, sigma_to_pressure
from tools.forecast_era5 import common_scores, height_at_pressure


class ExperimentDataTests(unittest.TestCase):
    def test_conservative_remap_crosses_seam_and_respects_cell_area(self):
        grid = SpectralGrid(4)
        lon = np.arange(8) * 45.
        for ascending in (np.arange(-67.5, 90, 45), np.linspace(-90, 90, 5)):
            lat = ascending[::-1]
            remap = AreaRemap(lat, lon, grid)
            field = np.arange(len(lat) * len(lon)).reshape(len(lat), len(lon)).astype(float)
            field[:, -1] += 40
            bounds = np.r_[-90, (ascending[1:] + ascending[:-1]) / 2, 90]
            area = np.diff(np.sin(np.deg2rad(bounds))) / 2
            self.assertAlmostEqual(grid.area_mean(remap(field)), np.average(field[::-1].mean(axis=1), weights=area))
            np.testing.assert_allclose(remap(np.ones_like(field)), 1.)
            np.testing.assert_allclose(remap.lon_weights[:, -1].sum(), grid.nlon / len(lon))
            field[:] = 4
            field[:, 0] = np.nan
            masked = remap(field)
            np.testing.assert_allclose(masked[np.isfinite(masked)], 4)

    def test_pressure_interpolation_and_terrain_mask(self):
        ps = np.array([[100000., 70000.]])
        p = np.array([100, 300, 500, 700, 850, 1000])
        sigma = np.array([.15, .45, .7, .95])
        values = np.broadcast_to(np.log(100*p)[:, None, None], (len(p), 1, 2))
        column = pressure_to_sigma(values, p, ps, sigma)
        np.testing.assert_allclose(column, np.log(sigma[:, None, None] * ps))
        result = sigma_to_pressure(column, sigma, ps, 85000)
        self.assertAlmostEqual(result[0, 0], np.log(85000))
        self.assertTrue(np.isnan(result[0, 1]))
        temperature = np.full((2, 1, 2), 280.)
        height = height_at_pressure(temperature, np.array([0, .5, 1]), ps, np.zeros_like(ps),
                                    85000, 287, 9.80665)
        self.assertAlmostEqual(height[0, 0], 287 * 280 * np.log(100000 / 85000) / 9.80665)
        self.assertTrue(np.isnan(height[0, 1]))
        with self.assertRaisesRegex(ValueError, "two"):
            sigma_to_pressure(column[:1], sigma[:1], ps, 85000)
        with self.assertRaisesRegex(ValueError, "two"):
            pressure_to_sigma(values[:1], p[:1], ps, sigma)

    def test_baseline_and_forecast_use_one_weighted_valid_mask(self):
        truth = np.zeros((2, 2))
        model = np.array([[100., np.nan], [3., 4.]])
        base = np.array([[8., 900.], [4., 3.]])
        mask = np.array([[False, True], [True, True]])
        score = paired_rmse(model, truth, base, [1., 2.], mask)
        self.assertAlmostEqual(score["model_rmse"], np.sqrt(12.5))
        self.assertEqual(score["model_rmse"], score["persistence_rmse"])
        self.assertAlmostEqual(score["fraction_of_globe"], 2/3)
        self.assertEqual(score["grid_cells"], 2)
        vector = paired_rmse(np.stack([model, model]), np.stack([truth, truth]),
                             np.stack([base, base]), [1., 2.], mask)
        self.assertAlmostEqual(vector["model_rmse"], 5.)

    def test_annual_forcing_area_time_weights_and_completeness(self):
        with TemporaryDirectory() as temp:
            source, dest = Path(temp) / "monthly.csv", Path(temp) / "annual.csv"
            with source.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["year", "month", "lat", "data"])
                for month in range(1, 13):
                    for lat in np.arange(-82.5, 90, 15):
                        writer.writerow([2000, month, lat, 300 + month + (abs(lat) < 30) * 10])
            annual_co2(source, dest, 2000, 2000)
            expected = 305 + np.average(np.arange(1, 13), weights=[calendar.monthrange(2000, m)[1] for m in range(1, 13)])
            self.assertAlmostEqual(float(dest.read_text().splitlines()[1].split(",")[1]), expected)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                annual_co2(source, dest, 1999, 2000)

    def test_three_way_score_excludes_both_forecasts_missing_columns(self):
        target = np.zeros((1, 4))
        baseline = np.array([[2., 5., 80., 500.]])
        a = {"daily_verification": [{}]}
        b = {"daily_verification": [{}]}
        direct = [(np.array([[3., 3., np.nan, 3.]]), np.array([[True, True, True, True]]))]
        nudged = [(np.array([[4., 4., 4., 4.]]), np.array([[True, False, True, False]]))]
        def samples(rows):
            return [{"T850_K": (f, target, baseline, mask)} for f, mask in rows]
        common_scores(a, b, samples(direct), samples(nudged), [1])
        da, nb = [v["daily_verification"][0]["T850_K"] for v in (a, b)]
        self.assertEqual((da["model_rmse"], nb["model_rmse"]), (3., 4.))
        self.assertEqual((da["persistence_rmse"], nb["persistence_rmse"]), (2., 2.))
        self.assertEqual(da["grid_cells"], nb["grid_cells"])
        self.assertEqual(da["grid_cells"], 1)


if __name__ == "__main__":
    unittest.main()
