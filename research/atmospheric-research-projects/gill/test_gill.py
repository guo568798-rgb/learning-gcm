import unittest
from dataclasses import replace
import numpy as np
from model import *

class GillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=Params(nx=96,modes=9)
        cls.s,cls.F,cls.r=steady(cls.p)
    def test_hermite_basis_and_galerkin_skew(self):
        y=np.linspace(-12,12,1001);B=basis(9,y);np.testing.assert_allclose(B@B.T*(y[1]-y[0]),np.eye(9),atol=2e-12)
        L=inviscid(.6,9);np.testing.assert_allclose(L+L.conj().T,0,atol=1e-14)
    def test_base_closed_form(self):
        q=analytic_symmetric(self.F,self.p)
        self.assertLess(np.linalg.norm(q-self.s)/np.linalg.norm(self.s),1e-11)
    def test_halved_different_source_obeys_superposition(self):
        s,_,_=steady(replace(self.p,strength=-.7))
        np.testing.assert_allclose(s,-.7*self.s,rtol=2e-10,atol=1e-12)
    def test_mirror_forcing_north_south(self):
        a,_,_=steady(replace(self.p,y0=.8));b,_,_=steady(replace(self.p,y0=-.8))
        sign=(-1.)**np.arange(self.p.modes)
        np.testing.assert_allclose(b,a*sign[None,None,:]*np.array([1,-1,1])[None,:,None],atol=1e-12)
    def test_closed_energy_budgets_and_modal_orthogonality(self):
        d=diagnostics(self.s,self.F,self.p,self.r)
        self.assertLess(d["budget_rel"],1e-12)
        self.assertAlmostEqual(d["kelvin_energy_fraction"]+d["rossby1_energy_fraction"]+d["rest_energy_fraction"],1,places=12)
        K,R=project_modes(self.s,self.p)
        self.assertLess(abs(np.vdot(K,R)),1e-13)
    def test_general_unequal_damping_and_odd_sources(self):
        p=replace(self.p,r=.11,eps=.22,sy=.7,y0=.6);s,F,res=steady(p);d=diagnostics(s,F,p,res)
        self.assertLess(d["budget_rel"],1e-12)
        with self.assertRaises(ValueError):analytic_symmetric(F,p)
    def test_green_function_matches_grid_kelvin(self):
        K,_=project_modes(self.s,self.p);a=kelvin_convolution(self.F,self.p,subdiv=30)
        self.assertLess(np.linalg.norm(a-K[:,2,0])/np.linalg.norm(a),1e-5)
    def test_block_cubic_and_eigenvectors(self):
        for k in [-1.8,-.4,0,.4,1.8]:
            for n in [1,2,3]:
                om=np.linalg.eigvalsh(1j*block(k,n))
                np.testing.assert_allclose(om**3-(k*k+2*n+1)*om-k,0,atol=5e-14)
    def test_directional_response_outside_source(self):
        d=diagnostics(self.s,self.F,self.p,self.r)
        self.assertGreater(d["east_kelvin_share"],.9)
        self.assertGreater(d["west_rossby1_share"],.9)
    def test_explicit_finite_difference_agrees(self):
        p=replace(self.p,nx=96,modes=6,r=.25,eps=.25)
        s,_,_=steady(p);rk=rk4_fd(p,tfinal=34,dt=.11)
        self.assertLess(np.linalg.norm(rk-s)/np.linalg.norm(s),.012)
    def test_free_packets_and_switch_off_decay(self):
        _,_,_,d=packets()
        self.assertAlmostEqual(d[0]["measured"],1,places=6)
        self.assertLess(abs(d[1]["measured"]-d[1]["theory"]),.004)
        self.assertLess(d[1]["measured"],0)
        K,R=project_modes(self.s,self.p);_,_,_,rows=switch_off(K,R,self.p)
        self.assertLess(max(abs(r["energy_ratio"]-r["expected_ratio"]) for r in rows),1e-12)
    def test_reject_zero_dissipation(self):
        with self.assertRaises(ValueError):steady(replace(self.p,r=0))
    def test_beta_removal_and_reversal(self):
        from controls import beta_controls
        rows=beta_controls(self.p)
        self.assertGreater(rows[0]["h_x_reflection_relative"],.2)
        self.assertLess(rows[1]["full_self_reflection_relative"],1e-12)
        self.assertLess(rows[2]["relative_to_x_reflected_positive_beta"],1e-12)
    def test_stationary_speed_damping_ambiguity(self):
        from controls import stationary_ambiguity
        rows=stationary_ambiguity()
        self.assertEqual(rows[0]["tail_scale_km"],rows[1]["tail_scale_km"])
        self.assertAlmostEqual(rows[1]["amplitude_relative"],.5)
        self.assertLess(rows[2]["normalized_shape_difference"],1e-14)

if __name__=="__main__":unittest.main()
