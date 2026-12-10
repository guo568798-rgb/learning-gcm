import unittest
import numpy as np
import check_dynamics as audit


class IndependentAudit(unittest.TestCase):
    def test_harmonic_retention_and_rejection(self):
        mu,w=np.polynomial.legendre.leggauss(32)
        lat=np.degrees(np.arcsin(mu)); lon=np.arange(64)*360/64
        # P_3^2 is proportional to mu(1-mu^2). Add an out-of-band m=24 field.
        retained=mu[:,None]*(1-mu[:,None]**2)*np.cos(2*np.radians(lon))
        discarded=np.sqrt(1-mu[:,None]**2)**24*np.sin(24*np.radians(lon))
        np.testing.assert_allclose(audit.sph_project(retained+discarded,lat,lon,21),retained,atol=1e-13)

    def test_threshold_sign(self):
        f=np.full((5,5),5.)
        f[2,2]=4.;self.assertAlmostEqual(audit.rise(f,2,2),1.)
        f[3,3]=2.;self.assertAlmostEqual(audit.rise(f,2,2),-2.)

    def test_energy_not_amplitude(self):
        r=audit.optimal()
        for a in r:self.assertAlmostEqual(a["energy_gain"],a["amplitude_gain"]**2)
        self.assertLess(r[0]["amplitude_gain"],1.65)
        self.assertGreater(r[0]["energy_gain"],2.69)

    def test_modal_crosscheck(self):
        s=audit.gill()
        self.assertAlmostEqual(sum(s[k] for k in ("kelvin_energy_fraction","rossby1_energy_fraction","rest_energy_fraction")),1.,places=8)
        self.assertGreater(s["packet"]["Kelvin"]["spectral_centroid_speed"],0.)
        self.assertLess(s["packet"]["Rossby_n1"]["spectral_centroid_speed"],0.)

    def test_pressure_bracket(self):
        s=audit.factorial()
        self.assertEqual(sum(v["total"] for v in s["vertical_bracket"]),9240)
        self.assertEqual(sum(v["finite_850"] for v in s["vertical_bracket"]),7900)
        for v in s["vertical_bracket"]:
            self.assertEqual(v["finite_without_bracket"],0)
            self.assertEqual(v["bracketed_but_missing"],0)


if __name__=="__main__":unittest.main()
