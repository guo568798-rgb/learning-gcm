"""Independent tests for the analytic, spectral and dynamical definitions."""
import unittest
from dataclasses import replace
import numpy as np
from qg import Box,Params,pvmat,phase_modes,closed,window,fastest,linear_exact


class TwoLayerTests(unittest.TestCase):
    def test_pv_roundtrip_and_real_symmetry(self):
        b=Box(32,16);q=b.initial([(1,2),(2,-1),(4,0)])
        np.testing.assert_allclose(b.to_pv(b.invert(q)),q,rtol=2e-14,atol=2e-15)
        self.assertLess(np.max(abs(np.fft.ifft2(q,norm="forward").imag)),1.e-15)

    def test_shearless_two_rossby_branches(self):
        p=replace(Params(),shear_si=0)
        k,l=.66,.39; a=k*k+l*l
        expected=np.sort([p.mean_si/p.uref-p.b/a,p.mean_si/p.uref-p.b/(a+1)])
        np.testing.assert_allclose(np.sort(phase_modes(k,l,p)[0]),expected,atol=2e-15)

    def test_beta_zero_optimum(self):
        p=replace(Params(),beta_si=0)
        self.assertAlmostEqual(fastest(p),np.sqrt(np.sqrt(2)-1),places=7)
        self.assertAlmostEqual(window(p)[1],1.0)

    def test_threshold_and_galilean(self):
        p=Params(); crit=2*p.beta_si*p.ld**2
        self.assertIsNone(window(replace(p,shear_si=crit*.999)))
        self.assertIsNotNone(window(replace(p,shear_si=crit*1.001)))
        k=.77;l=.15
        e1=np.sort_complex(phase_modes(k,l,p)[0])
        e2=np.sort_complex(phase_modes(k,l,replace(p,mean_si=p.mean_si+10))[0])
        np.testing.assert_allclose(e2,e1+1.,atol=1e-14)

    def test_inviscid_unforced_conservation(self):
        b=Box(24,18,p=replace(Params(),shear_si=0,mean_si=0,beta_si=0))
        # Random, smooth initial PV in both layers gives genuinely nonlinear
        # evolution and avoids unstable eigenvector degeneracies or single waves.
        h=np.random.default_rng(802).normal(size=(2,b.ny,b.nx))
        q=np.fft.fft2(h,norm="forward")*b.mask*np.exp(-.4*b.a)
        q[:,0,0]=0; energy=b.eddy_energy(q); enst=np.vdot(q,q).real
        self.assertGreater(np.linalg.norm(b.rhs(q)),.01)
        for _ in range(32): q=b.step(q,.025)
        self.assertAlmostEqual(b.eddy_energy(q)/energy,1,places=8)
        self.assertAlmostEqual(np.vdot(q,q).real/enst,1,places=8)

    def test_jacobian_and_energy_conversion(self):
        b=Box(36,18)
        pure=b.initial([(3,1)],.25)
        np.testing.assert_allclose(b.rhs(pure),b.rhs(pure,False),atol=1e-15)
        mixed=b.initial([(3,1),(4,0),(3,-1)],1.)
        self.assertGreater(np.linalg.norm(b.rhs(mixed)-b.rhs(mixed,False)),1e-6)
        d=b.diagnostics(mixed)
        self.assertLess(abs(d["budget_residual"]),1e-12)
        self.assertAlmostEqual(d["ke"]+d["ape"],d["energy"],places=14)

    def test_spectral_rk4_and_independent_analytic_growth(self):
        b=Box(24,12);q0=b.initial([(4,0)]);q=q0.copy()
        k=b.kx[0,4]; c,D,s=closed(k,0,b.p)
        for _ in range(20): q=b.step(q,.05,False)
        ratio=q[0,0,4]/q0[0,0,4]
        self.assertLess(abs(ratio-np.exp(s-1j*k*c)),1e-8)
        np.testing.assert_allclose(q,linear_exact(b,q0,1),atol=8e-11)

if __name__=="__main__": unittest.main()
