import tempfile
import unittest
from pathlib import Path
import numpy as np
import hindcast as h

class CausalHindcasts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.time=np.arange(h.idx(1950,1),h.idx(2003,12)+1)
        rng=np.random.default_rng(1129)
        cls.temp=rng.normal(0,1,len(cls.time))
        cls.press=rng.normal(0,1,len(cls.time))

    def test_calendar_year_rollover(self):
        self.assertEqual(h.label(h.idx(1997,11)+3),'1998-02')

    def test_missing_month_keeps_spacing(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'in.csv'; f.write_text('year,month,nino34,soi\n2000,1,1,1\n2000,3,3,3\n')
            dates,x,q=h.load_series(f)
            self.assertEqual(h.label(dates[1]),'2000-02')
            self.assertTrue(np.isnan(x[1]) and np.isnan(q[1]))

    def test_future_poison_invariance_and_soi_release_lag(self):
        i=450;t=self.temp.copy();p=self.press.copy()
        old=h.forecast_at(self.time,t,h.make_features(self.time,t,p),i,9)
        t[i+1:]=1e9;p[i:]=-1e9
        new=h.forecast_at(self.time,t,h.make_features(self.time,t,p),i,9)
        self.assertEqual(old,new)
        self.assertLessEqual(new[1]['latest_train_target'],h.label(self.time[i]))

    def test_persistence_season_and_training_cutoff(self):
        i=500;x=h.make_features(self.time,self.temp,self.press)
        p,m=h.forecast_at(self.time,self.temp,x,i,6)
        self.assertEqual(p['persistence'],self.temp[i])
        self.assertEqual(m['latest_train_target'],h.label(self.time[i]))
        # Rebuild independently from scalar origin dates.
        eligible=[j for j in range(3,i+1) if j+6<=i and self.time[j]%12==self.time[i]%12]
        self.assertEqual(m['season_train_n'],len(eligible))
        self.assertAlmostEqual(p['climatology'],np.mean(self.temp[np.array(eligible)+6]))
        self.assertTrue(0<=m['damped_slope']<=1)

    def test_scaling_training_and_constant_column(self):
        x=np.array([[0,1],[1,1],[2,1],[3,1]],float); y=np.array([1,3,5,7.])
        expected=h.fit_ridge(x,y,np.array([4.,1.]))
        self.assertAlmostEqual(expected,h.fit_ridge(x*np.array([5,1])+3,y,np.array([23.,4.])))
        self.assertAlmostEqual(h.fit_ridge(x,np.full(4,2.),np.array([999.,1.])),2.)

    def test_mae_rmse_and_bootstrap_pair_consistency(self):
        rows=[dict(origin=f'{y}-01',actual=0.,a=2.,b=1.) for y in range(1991,2010)]
        ci=h.contrast(rows,'a','b',B=150)
        for k in ['diff_rmse','lo','hi']: self.assertEqual(ci[k],1.)
        draws=h.boot_index(10,3,5,123)
        for draw in draws:
            for a in (0,3,6):
                self.assertEqual((draw[a+1]-draw[a])%10,1)
                self.assertEqual((draw[a+2]-draw[a+1])%10,1)

    def test_raw_archive_alignment(self):
        path=h.ROOT/'data'/'indices.csv'
        if not path.is_file():self.skipTest('no observational snapshot')
        t,x,q=h.load_series(path)
        self.assertTrue(np.all(np.diff(t)==1))
        self.assertTrue(np.nanmax(np.abs(x))<10 and np.nanmax(np.abs(q))<15)
        self.assertEqual(len(set(t)),len(t))

if __name__=='__main__':unittest.main()
