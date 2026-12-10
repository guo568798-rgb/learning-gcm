import unittest
import numpy as np
import hindcast as h


class ForecastChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.st, cls.w, cls.monthly = h.load_inputs(h.ROOT/"data")

    def test_djf_across_new_year_and_cutoff(self):
        z=self.monthly.copy()
        y=1983
        expected=(z[y-1,12]+z[y,1]+z[y,2])/3
        for m in range(3,13): z[y,m]=999
        z[y-1,1]=999
        self.assertAlmostEqual(h.djf(z,y),expected,places=13)

    def test_station_history(self):
        self.assertEqual(set(h.YEARS)-set(self.st["hefei"]),{1960,1969,1970,1977})
        self.assertEqual(set(h.YEARS),set(self.st["nanjing"]))

    def test_no_outcome_leakage_or_future_predictor(self):
        s=self.st["hefei"]
        y=1988
        past=[t for t in s if t<y]
        r=h.predict_one(s,self.w,y,"hot_days",past)
        altered={t:{k:(v if t<y else 99999.) for k,v in row.items()} for t,row in s.items()}
        altered_w={t:(v if t<=y else -999.) for t,v in self.w.items()}
        p=h.predict_one(altered,altered_w,y,"hot_days",past)
        self.assertEqual([r[k] for k in h.MODEL],[p[k] for k in h.MODEL])
        self.assertEqual(p["observed_days"],99999.)
        with self.assertRaises(ValueError):
            h.predict_one(s,self.w,y,"hot_days",past+[y])

    def test_climate_and_linear_signal(self):
        yrs=np.arange(1956,1990)
        idx={int(y):(-1.)**i*(.5+i%4) for i,y in enumerate(yrs)}
        station={int(y):{"hot_days":20.+.1*(y-1956)+.7*idx[y]} for y in yrs}
        y=1986; prev=[int(t) for t in yrs if t<y]
        q=h.predict_one(station,idx,y,"hot_days",prev)
        self.assertAlmostEqual(q["trend_djf"],station[y]["hot_days"],places=10)
        self.assertAlmostEqual(q["climatology"],np.mean([station[t]["hot_days"] for t in prev]))
        self.assertAlmostEqual(q["winter_slope_days_per_c"],.7,places=11)

    def test_common_hindcast_calendar(self):
        rr=h.build(self.st,self.w,"common_expanding")
        for loc in h.STATIONS:
            d=[r for r in rr if r["station"]==loc and r["target"]=="warm_nights"]
            self.assertEqual([r["year"] for r in d],list(range(1980,2008)))
            self.assertEqual(d[0]["n_train"],24 if loc=="nanjing" else 20)
            self.assertTrue(all(r["train_last"]<r["year"] for r in d))
            self.assertTrue(all(0<=r[k]<=92 for r in d for k in h.MODEL))

    def test_block_draw_pairing(self):
        m=h.sample_indices(28,4,100)
        self.assertEqual(m.shape,(100,28))
        for j in (0,4,8,12,16,20,24):
            self.assertTrue(np.all((m[:,j+1:j+4]-m[:,j:j+3])%28==1))
        np.testing.assert_array_equal(m,h.sample_indices(28,4,100))


if __name__=="__main__": unittest.main()
