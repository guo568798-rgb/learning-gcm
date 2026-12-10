import unittest
import numpy as np
from atlantic import load, compute, series_cpc, haversine

class ReconstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.yrs,cls.lat,cls.lon,cls.z=load()
        cls.table,cls.target,cls.pred,_,cls.pattern=compute(cls.yrs,cls.lat,cls.lon,cls.z,1992,0,4)

    def test_source_bounds_and_calendar(self):
        np.testing.assert_array_equal(self.yrs,np.arange(1948,2013))
        self.assertEqual(self.z.shape,(65,29,49));self.assertGreater(self.z.min(),4900)
        # Independently tabulated CPC values for DJF ending in February 1951.
        np.testing.assert_allclose(series_cpc(np.array([1951])),[(-1.03-0.42+0.35)/3])
        self.assertTrue(np.isnan(series_cpc(np.array([1950]))[0]))

    def test_projection_direct_svd(self):
        keep=self.lat<=80
        f=self.z[:45,keep,:];x=(f-f.mean(0))*np.sqrt(np.cos(np.deg2rad(self.lat[keep])))[None,:,None]
        u,s,_=np.linalg.svd(x.reshape(45,-1),full_matrices=False)
        self.assertAlmostEqual(s[0]**2/s.dot(s),self.table['train_eof1_fraction'],places=11)
        raw=u[:,0]/u[:,0].std(ddof=1)
        self.assertAlmostEqual(abs(np.corrcoef(raw,self.target[:45])[0,1]),1,places=11)

    def test_future_changes_leave_fitted_model_unchanged(self):
        z=self.z.copy();z[50:,7:12,18:23]+=800
        _,t,p,_,pat=compute(self.yrs,self.lat,self.lon,z,1992,0,4)
        np.testing.assert_allclose(self.pattern,pat,equal_nan=True)
        np.testing.assert_allclose(t[:45],self.target[:45]);np.testing.assert_allclose(p[:45],self.pred[:45])
        self.assertGreater(abs(t[55]-self.target[55]),.1)

    def test_remote_mask_and_bounds(self):
        a,b=np.meshgrid(self.lat,self.lon,indexing='ij')
        mask=(a<=80)&(haversine(a,b,37.5,-25)>750)&(haversine(a,b,65,-22.5)>750)
        m,*_=compute(self.yrs,self.lat,self.lon,self.z,1992,750,4)
        self.assertEqual(m['n_grid'],int(mask.sum()))
        self.assertLess(m['n_grid'],self.table['n_grid'])
        self.assertGreaterEqual(m['oracle_full_field_spatial_skill'],m['scores']['two_site_fit']['spatial_skill'])

if __name__=="__main__": unittest.main()
