import math
import unittest

import numpy as np

import finite_time as f


class IndependentChecks(unittest.TestCase):
    def test_analytic_beta_zero_peak(self):
        w, rate = f.maximum(lambda w: f.modal_rate(2*np.pi/(w*1000),0,24,beta=0), 1800,18000)
        self.assertAlmostEqual(w/(2*np.pi*f.RADIUS/1000/math.sqrt(math.sqrt(2)-1)), 1, places=6)
        self.assertAlmostEqual(rate*f.RADIUS/12,math.sqrt(2)-1,places=12)

    def test_shift_in_mean_wind_changes_only_phase(self):
        k=2*np.pi/5.7e6; t=3*f.DAY
        P=f.propagation(k,0.,12,t)
        shifted=f.propagation(k,0.,12,t,mean=f.MEAN_WIND+7.)
        np.testing.assert_allclose(shifted,np.exp(-1j*k*t*7)*P,atol=5e-14)

    def test_no_shear_preserves_energy(self):
        P=f.propagation(1.4e-6,0.8e-6,0,4*f.DAY)
        np.testing.assert_allclose(P.conj().T@P,np.eye(2),atol=3e-15)

    def test_subcritical_and_optimal_gain(self):
        k=2*np.pi/5.4e6; t=3*f.DAY
        c,D=f.modes(k,0,12)
        self.assertGreater(D,0)
        gain,z,_=f.optimum(k,0,12,t)
        self.assertGreater(gain,4)
        self.assertTrue(np.isclose(np.linalg.norm(z),1))
        self.assertAlmostEqual(np.linalg.norm(f.integrate_q_in_layers(k,0,12,t,z))**2,gain,places=9)
        # For one neutral mode energy remains unchanged. The optimal linear
        # combination is different and grows over the chosen horizon.
        C,w=f.scalar_system(k,0,12)
        vals,vecs=np.linalg.eig(C)
        self.assertTrue(np.all(np.isreal(vals)))
        P=f.propagation(k,0,12,t)
        for i in range(2):
            y=vecs[:,i]*np.sqrt(w)
            self.assertAlmostEqual(np.linalg.norm(P@y)/np.linalg.norm(y),1.,places=12)

    def test_envelope_is_not_a_trajectory(self):
        k=2*np.pi/5.4e6
        _,z,_=f.optimum(k,0,12,3*f.DAY)
        P7=f.propagation(k,0,12,7*f.DAY)
        self.assertLess(np.linalg.norm(P7@z)**2, f.optimum(k,0,12,7*f.DAY)[0])
        _,D=f.modes(k,0,12)
        T=math.pi/(k*math.sqrt(D))
        self.assertAlmostEqual(np.linalg.norm(f.propagation(k,0,12,T)@z)**2,1.,places=13)

    def test_instantaneous_energy_conversion(self):
        k,ell=1.1e-6,0.33e-6; shear=12.; C,w=f.scalar_system(k,ell,shear)
        psi=np.array([1.0-0.2j,0.3-0.9j])*1e6
        bt,bc=(psi[0]+psi[1])/2.,(psi[0]-psi[1])/2.
        z=np.array([bt,bc])*np.sqrt(w)
        # Real-valued Re(psi e^(ikx)) waves: E=0.5*z^H z in this convention.
        zdot=-1j*k*(np.sqrt(w[:,None]/w[None,:])*C)@z
        dE=np.real(np.vdot(z,zdot))
        F=1./(2*f.RADIUS**2)
        layer_flux=.5*F*shear*k*np.imag(psi[0]*psi[1].conjugate())
        self.assertAlmostEqual(dE/layer_flux,1.,places=13)

if __name__=="__main__":unittest.main()
