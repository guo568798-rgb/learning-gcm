import unittest

import numpy as np

from learning_gcm.long_diagnostics import AIR, NET, OCEAN, SKIN, research_metrics


class LongDiagnosticTests(unittest.TestCase):
    def test_control_drift_doubling_window_and_gregory_regression(self):
        years = np.arange(165)
        ctrl = {field: 1 + 0.01 * years for field in (AIR, SKIN, NET, OCEAN)}
        cases = {"control": ctrl, "control-cold": ctrl, "historical": ctrl, "historical-cold": ctrl,
                 "spinup": ctrl}
        cases["one-percent"] = {field: series[:140] + years[:140] / 70 for field, series in ctrl.items()}
        warming = 4 * (1 - np.exp(-years[:150] / 25))
        cases["abrupt4x"] = {field: series[:150] + warming for field, series in ctrl.items()}
        cases["abrupt4x"][NET] = ctrl[NET][:150] + 8 - 2*warming
        # The standard tutorial fit excludes the first annual transient.
        cases["abrupt4x"][NET][0] += 100
        result = research_metrics(cases)
        air = result["idealized_warm_member"][AIR]
        self.assertAlmostEqual(air["tcr_years_61_to_80_K"], 69.5 / 70)
        self.assertAlmostEqual(air["gregory_intercept_W_m2"], 8)
        self.assertAlmostEqual(air["gregory_slope_W_m2_K"], -2)
        self.assertAlmostEqual(air["effective_ecs_K"], 2)
        self.assertAlmostEqual(air["gregory_r_squared"], 1)
        self.assertAlmostEqual(result["historical_members"]["cold"][AIR]["2005_2014_experiment_minus_same_year_control"], 0)


if __name__ == "__main__":
    unittest.main()
