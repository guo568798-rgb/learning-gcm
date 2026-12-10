import unittest
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ridge import *
from ray_demo import signal,phase_map

class RidgeTests(unittest.TestCase):
    def setUp(self):
        self.f=np.fft.rfftfreq(128)
        self.k=np.rint(np.fft.fftfreq(72)*72).astype(int)
    def test_log_powerlaw_exactly_zero(self):
        f=self.f; s=weights(f,SPEEDS,DEFAULT_K,.22)
        arr=np.maximum(f,.00001)[:,None]**-2.45 * DEFAULT_K[None,:]**-.73
        np.testing.assert_allclose(scores_only(np.log(arr),s),0,atol=5e-14)
    def test_outside_guard(self):
        with self.assertRaises(ValueError):weights(self.f,[200],DEFAULT_K,.22)
    def test_energy_scale_invariance(self):
        rng=np.random.default_rng(43);p=rng.lognormal(size=(5,65,72));scale=rng.lognormal(size=(5,1,72))
        np.testing.assert_allclose(score_cube(p,self.f,self.k),score_cube(p*scale,self.f,self.k),atol=5e-14)
    def test_fold_selection_has_no_access_to_held_year(self):
        rng=np.random.default_rng(922);a=rng.normal(size=(5,2,len(SPEEDS),5,5))
        train=[0,1,3,4];before=fold(a,train,2)
        a[2]=a[2]*3+35
        after=fold(a,train,2)
        self.assertEqual(before["c"],after["c"]);self.assertEqual(before["train_score"],after["train_score"])
        self.assertNotEqual(before["east"],after["east"])
        with self.assertRaises(ValueError):fold(a,[0,1,2],2)
    def test_permutation_control_uses_all_120(self):
        a=np.zeros((5,2,len(SPEEDS),5,5));a[:,0]=np.eye(5)
        d=fold(a,[0,1,2,3],4)
        self.assertEqual(d["permutations"],120);self.assertAlmostEqual(d["perm_upper_fraction"],1/120)
    def test_identical_observation_under_different_intrinsic_depths(self):
        args=(np.arange(80),72,[3,4],[.1,-.3],[1.,.7])
        np.testing.assert_array_equal(signal(*args,c=12,mean_u=4),signal(*args,c=16,mean_u=0))
        self.assertNotEqual(apparent_depth(12),apparent_depth(16))
    def test_spatial_current_travel_speed(self):
        phase,t,local=phase_map(144,16,0,5)
        self.assertAlmostEqual(CIRC/(t*86400),np.sqrt(16**2-5**2),places=11)
        self.assertTrue(np.all(np.diff(phase)>0))
        with self.assertRaises(ValueError):phase_map(72,3,0,5)
    def test_odd_shape_generates_phase_locked_harmonics(self):
        phase,travel,_=phase_map(72,16)
        t=np.arange(64);v=signal(t,72,[3,6],[0,0],[1,.6])
        theta=3*(phase[None,:]-2*np.pi*t[:,None]/travel)
        np.testing.assert_allclose(v,np.cos(theta)+.6*(2*np.cos(theta)**2-1),atol=5e-14)
    def test_fixed_period_is_invariant_to_k_relabel_and_fools_ray(self):
        f=np.maximum(self.f,.00001); amp=1+3*np.exp(-.5*(np.log(6*f)/.095)**2)
        p=np.stack([np.broadcast_to(amp[:,None],(65,72))]*5)
        cube=score_cube(p,self.f,self.k)
        d=fold(cube,[0,1,2,3],4)
        self.assertGreater(d["east"],.1);self.assertAlmostEqual(d["gain_permutation_median"],0,places=12)
    def test_selected_speed_recovers_known_ridge(self):
        result=simulate(self.f,draws=12,seed=128)
        rd={d["case"]:d for d in result}
        self.assertEqual(rd["power_law_red"]["population_c"],None)
        self.assertEqual(rd["coherent_multik_16"]["population_c"],16)
        self.assertGreater(rd["coherent_multik_16"]["within_2_mps"],.95)
        self.assertLess(abs(rd["power_law_red"]["held_score"]),.1)

if __name__=="__main__":unittest.main()
