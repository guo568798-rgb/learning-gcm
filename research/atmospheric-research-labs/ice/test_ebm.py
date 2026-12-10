import unittest
from dataclasses import replace
import numpy as np
from ebm import Model,Params
from run import all_at,major


class TestBalances(unittest.TestCase):
    def test_geometry_and_uniform_mean_insolation(self):
        for n in (18,59,120):
            m=Model(Params(n=n))
            self.assertAlmostEqual(m.q.mean(),.25,places=14)
            self.assertTrue((m.q>0).all())

    def test_mosaic_diffusion_conserves_heat(self):
        m=Model(Params(n=70));rng=np.random.default_rng(5); t=rng.normal(size=70)
        r=m.flux(t,1361)
        net=(1361*m.q*m.absorptivity(t)[0]-m.p.A-m.p.B*t).mean()
        self.assertAlmostEqual(r.mean(),net,places=11)
        np.testing.assert_allclose(m.linear,m.linear.T)

    def test_legendre_uniform_albedo_solution(self):
        p=Params(n=48,alpha_o=.38,alpha_i=.38);m=Model(p)
        for s in (980,1361,1780):
            t=m.analytic(s,.38)
            np.testing.assert_allclose(m.flux(t,s),0,atol=2e-10)
            self.assertAlmostEqual(t.mean(),(s*.62/4-p.A)/p.B,places=12)
            self.assertLess(m.largest_rate(t,s),0)
            np.testing.assert_allclose(m.evolve(t,[s]*10)[-1],t,atol=2e-10)

    def test_jacobian(self):
        m=Model(Params(n=20));t=np.linspace(-20,3,20);d=np.random.default_rng(4).normal(size=20)
        h=2e-5;s=1370
        numeric=(m.flux(t+h*d,s)-m.flux(t-h*d,s))/(2*h)
        np.testing.assert_allclose(numeric,m.jac(t,s)@d,rtol=2e-8,atol=5e-8)

    def test_cell_average_matches_no_feedback_continuation(self):
        m=Model(Params(n=20,alpha_o=.4,alpha_i=.4))
        br=m.branch(1.0)
        self.assertEqual(m.folds(br),[])
        for mt,t,s in br[::15]:
            np.testing.assert_allclose(t,m.analytic(s,.4),rtol=0,atol=2e-8)

    def test_large_ice_branch_and_warm_caps_are_distinct(self):
        m=Model(Params(n=60));br=m.branch(.4);f=m.folds(br)
        self.assertEqual([z["kind"] for z in f],["max","min","max","min"])
        q,z=major(f)
        self.assertLess(q["S"],f[-1]["S"]-25)
        self.assertGreater(z["S"]-q["S"],400)
        eqs=all_at(m,br,1331)
        self.assertEqual(len(eqs),5)
        self.assertEqual(sum(v<0 for _,v in eqs),3)
        self.assertLess(max(abs(m.largest_rate(x["T"],x["S"])) for x in f),1e-4)

    def test_imex_time_order_on_radiative_relaxation(self):
        p=Params(n=10,s2=0,alpha_o=.3,alpha_i=.3);m=Model(p);s=1361
        initial=np.zeros(10); Tstar=(s*.7/4-p.A)/p.B
        exact=Tstar*(1-np.exp(-p.B*2/p.C))
        errors=[abs(m.evolve(initial,np.full(round(2/dt),s),dt)[-1].mean()-exact) for dt in (.1,.05)]
        self.assertGreater(errors[0]/errors[1],1.9);self.assertLess(errors[0]/errors[1],2.1)


if __name__=="__main__":unittest.main()
