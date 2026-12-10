"""Forecast extension tests. Run with: python -m unittest test_forecast"""
import unittest
from dataclasses import replace
from unittest.mock import patch
import numpy as np

import experiment
from experiment import Config, NAMES, rk4, rmse, simulate
from forecast import forecast, summarize


class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = replace(Config(), spinup_steps=40, cycles=4, burn_in=0, members=6)
        cls.history, _, _, _, cls.final = simulate(71, cls.cfg, return_final=True)

    def test_lead_zero_matches_last_analysis(self):
        results = forecast(self.final, self.cfg, intervals=0)
        expected = {r["network"]:r["analysis_rmse"] for r in self.history
                    if r["cycle"] == self.cfg.cycles}
        for row in results:
            self.assertEqual(row["lead_model_time"], 0.)
            self.assertAlmostEqual(row["rmse"], expected[row["network"]], places=14)

    def test_no_observations_during_forecast_and_correct_member_integration(self):
        final_copy = {k:v.copy() for k, v in self.final.items()}
        # Disable the baseline assimilation and RNG: no new observations can
        # be generated or assimilated during the forecast in this test.
        with patch.object(experiment, "analyze", side_effect=AssertionError("analysis after cutoff")), \
             patch.object(np.random, "default_rng", side_effect=AssertionError("RNG after cutoff")):
            rows = forecast(self.final, self.cfg, intervals=3)
        for key in final_copy:
            np.testing.assert_array_equal(final_copy[key], self.final[key])
        truth = final_copy["truth"]
        paths = final_copy["uniform10"]
        mean_only = paths.mean(axis=0)
        for _ in range(3 * self.cfg.steps_per_cycle):
            truth = rk4(truth, self.cfg.dt, self.cfg.forcing)
            paths = np.array([rk4(member, self.cfg.dt, self.cfg.forcing) for member in paths])
            mean_only = rk4(mean_only, self.cfg.dt, self.cfg.forcing)
        final_row = next(r for r in rows if r["lead_step"] == 3 and r["network"] == "uniform10")
        self.assertAlmostEqual(final_row["rmse"], rmse(paths.mean(axis=0) - truth), places=14)
        self.assertAlmostEqual(final_row["spread"], np.sqrt(paths.var(axis=0, ddof=1).mean()), places=14)
        self.assertGreater(abs(final_row["rmse"] - rmse(mean_only - truth)), 1e-6)

    def test_paired_comparison(self):
        rows = [dict(seed=s, lead_step=0, lead_model_time=0., network=k, rmse=offset + s,
                     spread=1.) for s in (0, 1, 2) for k, offset in zip(NAMES, (3., 1., 2., 0.5))]
        summary, pairs = summarize(rows)
        pair = next(r for r in pairs if r["left"] == "cluster10")
        self.assertEqual((pair["mean_rmse_difference"], pair["ci95_low"], pair["ci95_high"]),
                         (1., 1., 1.))
        self.assertEqual(pair["n_left_worse"], 3)
        self.assertEqual(next(r for r in summary if r["network"] == "uniform10")["mean_rmse"], 2.)


if __name__ == "__main__":
    unittest.main()
