import unittest,csv,json
import numpy as np
from energy48 import ROOT,geo,energy
class DirectionTests(unittest.TestCase):
    def test_circle_and_dateline(self):
        d,t=geo(np.array([0.]),np.array([179.]),np.array([0.]),np.array([-179.]))
        self.assertAlmostEqual(float(t[0]),np.pi/2);self.assertAlmostEqual(float(d[0]),6371*np.deg2rad(2))
    def test_score_and_rotation(self):
        x=np.array([[0.,0.],[2.,0.]]);y=np.array([[0.,0.],[1.,0.]])
        np.testing.assert_allclose(energy(x,y),[.5,.5])
        rot=np.array([[0.,1.],[-1.,0.]])
        np.testing.assert_allclose(energy(x@rot,y@rot),energy(x,y))
    def test_archive_and_train_separation(self):
        out=ROOT/"outputs";summary=json.loads((out/"summary.json").read_text())
        with (out/"members.csv").open() as f:m=list(csv.DictReader(f))
        self.assertEqual(len(m),192);self.assertTrue(all(int(r["issue"][:4])<=2009 for r in m))
        with (out/"storms.csv").open() as f:s=list(csv.DictReader(f))
        self.assertEqual(sum(int(r["n"]) for r in s),4552);self.assertTrue(all(int(r["season"])>=2010 for r in s))
        self.assertAlmostEqual(np.mean([float(r["gain_random"]) for r in s]),summary["random_minus_directed_km"],places=10)
        self.assertLess(summary["radial_max_mismatch_km"],1e-9)
if __name__=="__main__":unittest.main()
