from pathlib import Path
import sys, unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inverse import *

class InversionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s=stations();cls.para,cls.pred=catalogue(cls.s,[16.,18.],[4.,5.],[2000.,2400.])
        cls.idx=np.array([r["group"]=="equator_train" for r in cls.s])
        cls.sig=np.array([r["sigma"] for r in cls.s])
    def test_grid_transfer_agrees_with_direct_solver(self):
        for i,(c,t,w) in enumerate(self.para):
            p,L=config(c,t,w)
            ref=at_sites(steady(p)[0],p,L,c,self.s)
            np.testing.assert_allclose(self.pred[i],ref,atol=5e-13,rtol=1e-11)
    def test_unknown_amplitude_profiles(self):
        true=3;obs=self.pred[true]*37.1
        k,amp,chi=fit(self.pred,obs,self.sig,np.ones(len(obs),bool))
        self.assertEqual(k,true);self.assertAlmostEqual(amp[k],37.1,places=10);self.assertLess(chi[k],1e-20)
        _,amp,_=fit(self.pred,-obs,self.sig,np.ones(len(obs),bool));self.assertEqual(amp[true],0)
    def test_blind_data_cannot_enter_estimation(self):
        obs=self.pred[0]*40
        a=fit(self.pred,obs,self.sig,self.idx);obs[~self.idx]+=24891
        b=fit(self.pred,obs,self.sig,self.idx)
        for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
    def test_station_splits_use_distinct_locations(self):
        get=lambda group:{(r["x_km"],r["y_km"]) for r in self.s if r["group"] in group}
        a=get({"extra_east_u","equator_train","extra_train"});b=get({"blind"})
        self.assertFalse(a&b);self.assertEqual(len(b),24)
        self.assertEqual(len([r for r in self.s if r["group"] in {"extra_east_u","equator_train"}]),20)
    def test_noncoinciding_truth(self):
        self.assertFalse(np.any(np.isclose(CS,TRUE[0])));self.assertFalse(np.any(np.isclose(TAUS,TRUE[1])))
        self.assertFalse(np.any(np.isclose(WIDTHS,TRUE[2])))
    def test_common_physical_width_and_damping_time(self):
        for c in [12.,21.]:
            p,L=config(c,4.7,2250)
            self.assertAlmostEqual(p.sx*L,2250);self.assertAlmostEqual(p.sy*L,MERID_KM)
            self.assertAlmostEqual(L*1000/c/86400/p.r,4.7)
    def test_saved_blind_errors_recomputed_without_parameter_search(self):
        import csv
        base=HERE/"outputs"
        with (base/"fits.csv").open(encoding="utf-8") as f:fits=list(csv.DictReader(f))
        with (base/"blind_predictions.csv").open(encoding="utf-8") as f:rows=list(csv.DictReader(f))
        for fit0 in fits:
            rr=[r for r in rows if r["design"]==fit0["design"]]
            err=np.array([(float(r["predicted"])-float(r["observed"]))/self.sig[int(r["station_id"])] for r in rr])
            self.assertEqual(len(rr),72)
            self.assertAlmostEqual(float(np.sqrt(np.mean(err**2))),float(fit0["blind_weighted_rmse"]),places=11)
    def test_matched_sensor_budgets(self):
        with (HERE/"outputs"/"matched_geometry.csv").open(encoding="utf-8") as f:rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),4)
        for r in rows:
            self.assertEqual((int(r["sites"]),int(r["train_values"]),int(r["blind_values"]),int(r["reps"])),(5,15,72,64))

if __name__=="__main__":unittest.main()
