"""Run python -m unittest -v public_tests. An unchanged starter should fail."""
import unittest,math
import starter as student
def row(p,w):return dict(p_hpa=p,env_C=15.,env_gkg=w,parcel_C=16.,parcel_gkg=9.)
class PublicCases(unittest.TestCase):
    def test_identical_temperatures_have_moisture_buoyancy(self):
        self.assertGreater(student.excess(20,5,20,18),0.)
        self.assertAlmostEqual(student.excess(20,0,21,0),1.)
    def test_geometric_midpoint_and_missing(self):
        d=[row(1000,4),row(810,8),row(650,None)]
        a=student.prepare(d,900,"dry")
        self.assertEqual(a[-1][0],900)
        self.assertAlmostEqual(a[-1][1],(student.excess(15,4,16,9)+student.excess(15,8,16,9))/2)
        self.assertEqual(student.prepare(d,650,"stop")[-1][0],810)
        with self.assertRaises(ValueError):student.prepare(d,500,"dry")
    def test_known_energy_and_censoring(self):
        pts=[(1000*math.exp(-v),d) for v,d in zip((0,.1,.2,.3,.4),(-1,0,2,0,-1))]
        a=student.score(pts,1000)
        self.assertEqual(a["status"],"closed");self.assertAlmostEqual(a["cape"],.2*287.05)
        self.assertAlmostEqual(a["cin"],-.05*287.05)
        b=student.score(pts[:3],1000);self.assertEqual(b["status"],"open_top");self.assertIsNone(b["el_hpa"])
        c=student.score([(1000,-1),(900,-2)],950);self.assertEqual(c["status"],"no_lfc");self.assertIsNone(c["cin"])
