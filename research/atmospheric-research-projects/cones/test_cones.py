import csv
import gzip
import unittest
import xml.etree.ElementTree as ET
import numpy as np
import cones
from figures import bearing_point,project


class Validation(unittest.TestCase):
    def test_empirical_rank_and_zero(self):
        self.assertEqual(cones.empirical_radius([0,0,9]),0)
        self.assertEqual(cones.empirical_radius([1,5,2,4]),4)
        with self.assertRaises(ValueError): cones.empirical_radius([])

    def test_speed_across_dateline(self):
        speed,turn=cones.kinematics(0.,179.,0.,180.,0.,-179.)
        self.assertAlmostEqual(float(speed),18.5325,places=3)
        self.assertAlmostEqual(float(turn),0,places=7)

    def test_turn(self):
        _,a=cones.kinematics(0.,0.,0.,1.,1.,1.)
        self.assertAlmostEqual(float(a),90.,places=7)

    def test_unresolved_fixes(self):
        _,turn=cones.kinematics(23.,130.,23.,130.,23.,131.)
        self.assertTrue(np.isnan(turn))
        self.assertEqual(int(cones.group(np.asarray(20.),np.asarray(turn))),4)

    def test_weights(self):
        self.assertEqual(cones.weighted_radius([1,2,3],[4,1,1]),1)
        self.assertEqual(cones.estimate(np.arange(7),np.array(['a']*6+['b']),True),6)

    def test_cutoff(self):
        d={"lead":np.array([24]*4),"season":np.array([2008,2009,2009,2010]),
           "end":np.array(["2009-01-02","2010-01-01","2009-12-31","2010-01-15"],dtype="datetime64[h]"),
           "issue":np.array(["2009-01-01","2009-12-30","2009-12-31T12","2010-01-04"],dtype="datetime64[h]")}
        prior,test=cones.masks(d,2010,24,5)
        self.assertEqual(prior.tolist(),[True,False,False,False]);self.assertEqual(test.tolist(),[False,False,False,True])

    def test_forecast_year_errors_cannot_change_own_radius(self):
        d=cones.read();u,c,g,a=cones.apply(d,first=2010,last=2010)
        d["error"][d["season"]>=2010] += 10000.
        u2,c2,g2,a2=cones.apply(d,first=2010,last=2010)
        np.testing.assert_array_equal(c,c2)
        np.testing.assert_array_equal(u,u2)
        self.assertEqual(a,a2)

    def test_asymmetric_penalty_and_cluster_pairing(self):
        self.assertAlmostEqual(cones.pinball(3.,2.),2/3)
        self.assertAlmostEqual(cones.pinball(1.,2.),1/3)
        y=np.array([1.,2.,3.,4.,5.]);r=np.ones(5)
        k=cones.clustered_metrics(cones.measures(y,r,r),np.array(['a','a','b','b','c']),np.array([2000,2000,2000,2000,2001]),repeats=20)
        self.assertEqual(k['cover_delta_lo'],0);self.assertEqual(k['pinball_delta_km_hi'],0)

    def test_forecast_circle_geometry(self):
        p,q=bearing_point(26.,135.,65.,725.)
        self.assertAlmostEqual(float(cones.arc(26.,135.,p,q)),725.,places=8)
        self.assertAlmostEqual(np.hypot(*project(26.,135.,p,q)),725.,places=8)

    def test_saved_evaluation(self):
        with gzip.open(cones.OUT/"test_cases.csv.gz","rt") as f:r=list(csv.DictReader(f))
        self.assertEqual(len(r),19701)
        self.assertEqual(len({k['storm_id'] for k in r}),321)
        self.assertEqual(min(int(k['season']) for k in r),2010)
        for n in ["calibration.svg","maysak-circles.svg"]:
            self.assertTrue(ET.parse(cones.OUT/n).getroot().tag.endswith('svg'))


if __name__=="__main__":
    unittest.main()
