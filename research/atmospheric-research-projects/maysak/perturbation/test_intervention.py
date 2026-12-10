import csv,json,unittest
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
class Intervention(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (HERE/"summary.csv").open() as f:cls.rows=list(csv.DictReader(f))
    def test_all_design_and_zero(self):
        f=lambda r:(int(float(r["amplitude_hpa"])),int(float(r["width_km"])))
        self.assertEqual({f(r) for r in self.rows},{(a,w) for a in (-12,-6,-3,6) for w in (550,900)}|{(0,550)})
        zero=next(r for r in self.rows if f(r)==(0,550))
        self.assertLess(max(abs(float(zero[k])) for k in ["zero_u_diff","zero_v_diff","zero_ps_diff_Pa"]),2e-8)
    def test_mass_and_compensating_q(self):
        for r in self.rows:
            self.assertLess(abs(float(r["mean_delta_ps_Pa"])),1e-12)
            self.assertEqual(float(r["max_wind_change_at_launch_m_s"]),0.)
            self.assertEqual(float(r["max_temperature_change_at_launch_K"]),0.)
            self.assertLess(float(r["max_abs_q_adjustment_kgkg"]),7e-6)
    def test_linearity_at_launch(self):
        for width in (550,900):
            with np.load(HERE/"fields"/f"delta-6_s{width}.npz") as neg,np.load(HERE/"fields"/f"delta+6_s{width}.npz") as pos,np.load(HERE/"fields/delta+0_s550.npz") as zero:
                np.testing.assert_allclose(pos["ps"][0]+neg["ps"][0],2*zero["ps"][0],rtol=0,atol=2e-8)
    def test_counterfactual_not_postprocessed(self):
        for r in self.rows:
            self.assertAlmostEqual(float(r["vorticity_48h_error_km"]),1074.957,2)
            if float(r["amplitude_hpa"]):self.assertGreater(float(r["wind_48h_regional_RMS_change_m_s"]),.05)
if __name__=="__main__":unittest.main()
