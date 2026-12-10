import unittest
import numpy as np
import stress

class DisruptionChecks(unittest.TestCase):
    def test_sequence_without_lookahead(self):
        s=np.array([1.,2.,2.,0.,2.,2.,2.])
        np.testing.assert_array_equal(stress.alerts(s,1.5),[0,0,1,0,0,1,1])
        self.assertEqual(stress.intervals(stress.alerts(s,1.5)),[(2,2),(5,6)])

    def test_future_observations_cannot_change_previous_scores(self):
        w,_,_=stress.read();a,_=stress.scores(w)
        b=w.copy();b[510:]+=np.random.default_rng(2016).normal(0,25,size=b[510:].shape)
        c,_=stress.scores(b)
        for model in a:
            np.testing.assert_allclose(a[model][:510],c[model][:510],atol=1e-12,rtol=0)
            self.assertEqual(np.quantile(a[model][288:468],.95),np.quantile(c[model][288:468],.95))

    def test_climatology_independent_formula(self):
        w,_,_=stress.read();s,var=stress.scores(w)
        for k in [468,500,599]:
            m=w[:288][np.arange(288)%12==k%12].mean(0)
            self.assertAlmostEqual(s["monthly_climatology"][k],np.sqrt(np.mean(((w[k]-m)/w[:288].std(0))**2)))
        self.assertTrue(.90<sum(var)<.93)

    def test_independent_monthly_eof_residual(self):
        w,_,_=stress.read();s,_=stress.scores(w)
        z=(w-w[:288].mean(0))/w[:288].std(0)
        _,vec=np.linalg.eigh(z[:288].T@z[:288])
        for i in [480,510,531,599]:
            d=z[i]@vec[:,:5]
            self.assertAlmostEqual(np.sqrt(d@d/7.),s["two_eof_shape"][i])

    def test_test_windows_do_not_overlap_calibration(self):
        lab={t for j,_ in stress.REF for t in range(j,j+6)}
        self.assertEqual(len(lab),12)
        self.assertTrue(min(lab)>=468)
        self.assertEqual(stress.stamp(min(lab)),"2016-02")
        self.assertEqual(stress.stamp(max(lab)),"2020-05")

if __name__=="__main__": unittest.main()
