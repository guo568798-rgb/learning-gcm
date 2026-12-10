import unittest
import numpy as np
import design as d

class DesignChecks(unittest.TestCase):
    def test_loss_identity(self):
        a,b=d.data();R=np.sqrt(a.mean());g=R-np.sqrt(b.mean())
        self.assertEqual(len(a),28)
        self.assertAlmostEqual(d.mse_gain(R,g),(a-b).mean(),places=12)
    def test_identical_stream_and_zero(self):
        a=d.noise(np.array([0.]*28),30,4,5,100);np.testing.assert_array_equal(a,np.zeros(100))
        x=np.arange(28.)-13.5
        np.testing.assert_array_equal(d.noise(x,30,4,55,60),d.noise(x,30,4,55,60))
    def test_known_gaussian(self):
        q=d.normal_check(28.8,8.04)
        self.assertTrue(all(abs(r["analytic_power"]-r["simulated_power"])<.012 for r in q))
    def test_blocked_null_and_monotonicity(self):
        a,b=d.data();w=a-b;w-=w.mean()
        z=d.noise(w,30,4,512,8000);v=d.noise(w,30,4,1254,8000);thr=np.quantile(z,.95)
        self.assertLess(abs(np.mean(v>thr)-.05),.02)
        probs=[np.mean(v+d.mse_gain(8.04,g)>thr) for g in (0,.5,1.,2.)]
        self.assertEqual(probs,sorted(probs))

if __name__=="__main__":unittest.main()
