import tempfile
import unittest
from pathlib import Path
import numpy as np
from figures import filter_east
from spectra import annual_sign_test, axes, band_masks, parity, per_window, seasonal_residual, smooth_background, surrogates, temporal

class WaveTests(unittest.TestCase):
    def setUp(self):
        self.w=128; self.n=72
        self.lat=np.array([-10.,0.,10.])
        self.lon=np.arange(self.n)*2*np.pi/self.n; self.t=np.arange(self.w)
    def wave(self,k,nf,west=False):
        return np.cos(k*self.lon[None,:]+(1 if west else -1)*2*np.pi*nf*self.t[:,None]/self.w)
    def spec(self,x):
        return per_window(temporal(x[:,None,:],self.w,[0],taper=False,linear=False),np.ones(1))[0]
    def test_east_and_west_with_known_amplitude(self):
        for sign in [1,-1]:
            p=self.spec(self.wave(4,11,sign<0)); f,k=axes(self.w,self.n)
            j,i=np.unravel_index(np.argmax(p),p.shape)
            self.assertEqual((float(f[j]),int(k[i])),(11/self.w,4*sign))
            self.assertAlmostEqual(float(p[j,i]),.5,places=5)
    def test_spatial_mirror_interchanges_direction(self):
        rng=np.random.default_rng(931);x=rng.normal(size=(self.w,self.n));p=self.spec(x)
        np.testing.assert_allclose(self.spec(x[:,::-1]),p[:,(-np.arange(self.n))%self.n],atol=2e-9,rtol=2e-5)
    def test_parity_energy_identity(self):
        rng=np.random.default_rng(813);v=rng.normal(size=(self.w,3,16))
        s,a,wt=parity(v,self.lat)
        np.testing.assert_allclose(np.einsum("tlx,l->tx",s*s+a*a,wt),np.average(v*v,axis=1,weights=np.cos(np.deg2rad(self.lat))),atol=1e-12)
        self.assertTrue(np.all(a[:,0]==0))
        self.assertTrue(np.all(parity(np.repeat(v[:,:1],3,axis=1),self.lat)[1]==0))
        with self.assertRaises(ValueError):parity(v,self.lat+1)
    def test_parseval_after_window_mean_removal(self):
        rng=np.random.default_rng(123);v=rng.normal(size=(self.w,self.n))
        self.assertAlmostEqual(float(self.spec(v).sum()),float(((v-v.mean(0))**2).mean()),places=6)
    def test_exact_season_removal(self):
        t=np.arange(1100)*2*np.pi/365.2425
        x=10+5*np.cos(t)-2*np.sin(3*t)
        self.assertLess(np.max(np.abs(seasonal_residual(x[:,None,None]))),1e-10)
    def test_constant_background_and_symmetric_masks(self):
        f,k=axes(self.w,self.n);p=np.ones((len(f),len(k)))*3
        np.testing.assert_allclose(smooth_background(p,p),3)
        for east,west in band_masks(f,k).values():
            self.assertGreater(int(east.sum()),1)
            np.testing.assert_array_equal(east,west[:,(-np.arange(self.n))%self.n])
            self.assertFalse((east&west).any())
    def test_east_filter_passes_right_wave_rejects_left_and_other_band(self):
        a=self.wave(2,3); b=self.wave(2,3,west=True);c=self.wave(4,14)
        np.testing.assert_allclose(filter_east(a+2*b+c,band_masks,"mjo_box"),a,atol=2e-14)
        np.testing.assert_allclose(filter_east(a+2*b+c,band_masks,"kelvin_wedge"),c,atol=2e-14)
    def test_randomized_longitude_breaks_one_coherent_wave(self):
        a=self.wave(2,3);b=self.wave(4,14);z=temporal((a+b)[:,None,:],self.w,[0],False,False)
        wt=np.ones(1); f,k=axes(self.w,self.n);m=band_masks(f,k);null=surrogates(z,wt,f,k,17,21)
        obs=per_window(z,wt)[0]
        for band,(east,west) in m.items():
            self.assertLess(max(null[band]),obs[east].sum()/(obs[west].sum()+1e-10))
    def test_year_randomization_complete(self):
        self.assertEqual(annual_sign_test([(2,1)]*5),1/32)
        self.assertEqual(annual_sign_test([(1,1)]*5),1.)
    def test_published_observation_snapshot(self):
        from run import ROOT,load_data
        x,lat,lon,t=load_data(ROOT/"data"/"olr.npz")
        self.assertEqual((t[0],t[-1]),(np.datetime64("2000-01-01"),np.datetime64("2004-12-31")))
        self.assertTrue(float(x.min())>0 and float(x.max())<500)
        self.assertEqual(x.shape,(1827,13,144))

if __name__=="__main__":
    unittest.main()
