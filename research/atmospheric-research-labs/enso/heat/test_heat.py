import csv
import unittest
import numpy as np
from warm_water import HERE, LEADS, MODELS, at_origin, contains_spring, key, load_data, scores

class HeatHindcastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=load_data()

    def test_source_order_and_window(self):
        self.assertEqual((len(self.data),key(0),key(len(self.data)-1)),(562,"1980-01","2026-10"))
        self.assertTrue(np.isfinite(self.data).all())

    def test_no_future_information_including_releases(self):
        t=300
        base=at_origin(self.data,t,lag=2)
        perturbed=self.data.copy()
        perturbed[t+1:,:2]=np.nan
        perturbed[t-1:,2]=np.nan  # excludes t and t-1 whenever heat has lag 2
        exact=at_origin(perturbed,t,lag=2)
        for h in LEADS:
            np.testing.assert_array_equal([base[h][m] for m in MODELS],[exact[h][m] for m in MODELS])

    def test_calendar_baseline_is_refit(self):
        t=300; z=self.data.copy(); mm=np.arange(len(z))%12
        shifts=np.arange(12,dtype=float)**2/18.
        z[:,0]+=shifts[mm];z[:,1]-=3*shifts[mm];z[:,2]+=4*shifts[mm]
        a=at_origin(self.data,t,1);b=at_origin(z,t,1)
        for h in LEADS:
            for m in MODELS:
                expected=shifts[(t if m=='persistence' else t+h)%12]
                self.assertAlmostEqual(b[h][m]-a[h][m],expected,places=11)

    def test_spring_is_one_contiguous_calendar_season(self):
        yes=[t%12+1 for t in range(240,252) if contains_spring(t,6)]
        self.assertEqual(yes,[1,2,11,12])
        self.assertFalse(contains_spring(3,12))  # May this year + March/April next year is not a complete MAM

    def test_saved_main_scores(self):
        with (HERE/'results'/'hindcasts.csv').open(encoding='utf8') as f:
            subset=[r for r in csv.DictReader(f) if r['lead']=='6' and r['heat_delay']=='1']
        self.assertEqual(len(subset),300)
        for r in subset:
            for m in (*MODELS,"obs"): r[m]=float(r[m])
        got=scores(subset)
        with (HERE/'results'/'skill.csv').open(encoding='utf8') as f:
            stored=next(r for r in csv.DictReader(f) if r['lead']=='6' and r['heat_delay']=='1' and r['subset']=='all')
        for m in MODELS:self.assertAlmostEqual(got[m],float(stored[m]),places=12)

if __name__=='__main__':
    unittest.main()
