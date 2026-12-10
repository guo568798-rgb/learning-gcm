"""Run from the project directory: python -m unittest -v test_experiment."""
import unittest
from dataclasses import replace

import numpy as np

from experiment import (Config, NAMES, analyze, network_sites, paired,
                        periodic_taper, rk4, simulate, tendency)


class ModelTests(unittest.TestCase):
    def test_lorenz96_indexing_and_equilibrium(self):
        x = np.arange(40, dtype=float) / 3
        expected = [(x[(i+1)%40]-x[(i-2)%40])*x[(i-1)%40]-x[i]+8 for i in range(40)]
        np.testing.assert_allclose(tendency(x, 8), expected)
        np.testing.assert_array_equal(rk4(np.full(40, 8.0), .01), np.full(40, 8.0))

    def test_integrator_rotation_and_order(self):
        x = np.random.default_rng(6).normal(0, 2, 40)
        np.testing.assert_allclose(rk4(np.roll(x, 7), .01),np.roll(rk4(x,.01),7))
        reference = x.copy()
        for _ in range(64):
            reference = rk4(reference, .05/64)
        coarse = rk4(x,.05)
        fine = rk4(rk4(x,.025),.025)
        self.assertLess(np.linalg.norm(fine-reference), np.linalg.norm(coarse-reference)/8)

    def test_localization_periodicity_and_network_geometry(self):
        taper = periodic_taper(40, 4)
        np.testing.assert_allclose(taper, taper.T, rtol=0,atol=0)
        self.assertEqual(taper[0,0],1)
        self.assertEqual(taper[0,1],taper[0,39])
        self.assertTrue(np.all(taper[0,8:33] == 0))
        for offset in range(40):
            sites = network_sites(40,offset)
            self.assertEqual(len(set(sites["uniform10"])),10)
            self.assertEqual(len(set(sites["cluster10"])),10)
            self.assertEqual(len(set(range(40))-set(sites["uniform10"])-set(sites["cluster10"])),23)


class FilterTests(unittest.TestCase):
    def test_scalar_posterior_moments(self):
        x = np.array([[-1.0],[0.0],[1.0]])
        y = analyze(x,[0],[2.0],1.0,np.ones((1,1)))
        # Prior mean=0, unbiased P=1, R=1 -> posterior mean=1, P=1/2.
        self.assertAlmostEqual(y.mean(),1.0)
        self.assertAlmostEqual(y.var(ddof=1),0.5)
        np.testing.assert_array_equal(x[:,0],[-1,0,1])

    def test_empty_network_then_local_observation(self):
        x = np.tile(np.arange(5)[:,None],(1,40)).astype(float)
        taper = periodic_taper(40,4)
        np.testing.assert_array_equal(analyze(x,[],[],1,taper,1.2),x)
        posterior = analyze(x,[0],[8],1,taper)
        np.testing.assert_allclose(posterior[:,8:33],x[:,8:33])
        self.assertGreater(posterior[:,39].mean(),x[:,39].mean())
        with self.assertRaises(ValueError):
            analyze(x,[0],np.ones(40),1,taper)

    def test_reproducibility_and_free_control(self):
        cfg = replace(Config(),cycles=4, burn_in=1, spinup_steps=10, members=5)
        a = simulate(12,cfg)
        self.assertEqual(a,simulate(12,cfg))
        b = simulate(12,replace(cfg,sigma_obs=2.0))
        afree = [r for r in a[0] if r["network"]=="free"]
        bfree = [r for r in b[0] if r["network"]=="free"]
        self.assertEqual(afree,bfree)
        self.assertTrue(all(r["prior_rmse"]==r["analysis_rmse"] for r in afree))
        initial_errors = [r["prior_rmse"] for r in a[0] if r["cycle"]==1]
        np.testing.assert_array_equal(initial_errors,np.full(len(NAMES),initial_errors[0]))
        for r in a[1]:
            raw = [x["analysis_rmse"] for x in a[0]
                   if x["cycle"]>cfg.burn_in and x["network"]==r["network"]]
            self.assertAlmostEqual(r["analysis_rmse"], np.mean(raw))

    def test_differences_paired_by_seed(self):
        data = [{"seed":s,"network":net,"analysis_rmse":s+offset}
                for s in (11,3,17) for net,offset in [("a",2.),("b",.5)]]
        v = paired("a","b","analysis_rmse",data)
        self.assertEqual(v["seed_differences"],[1.5]*3)
        self.assertEqual(v["bootstrap95"],[1.5,1.5])


if __name__ == "__main__":
    unittest.main()
