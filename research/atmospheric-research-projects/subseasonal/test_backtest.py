import csv
from datetime import date,timedelta
import unittest
import numpy as np
import verify_backtest as h


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r,cls.t=h.load(h.ROOT/"data")
        cls.s={y:h.summer_rows(cls.r,cls.t,y)[0] for y in range(1979,2008)}

    def test_dates_gap_and_event_coverage(self):
        for y,rows in self.s.items():
            self.assertEqual(len(rows),10)
            seen=set()
            for q in rows:
                d0=lambda k:date.fromisoformat(q[k])
                self.assertEqual(d0("target_start")-d0("issue"),timedelta(days=14))
                self.assertEqual(d0("target_start")-d0("information_end"),timedelta(days=15))
                self.assertEqual(d0("information_end")-d0("information_start"),timedelta(days=6))
                for j in range(7):
                    d=d0("target_start")+j*h.D
                    self.assertNotIn(d,seen);seen.add(d)
                self.assertEqual(sum(map(int,q["observed_sequence"])),q["warm_nights"])
            self.assertEqual((min(seen),max(seen),len(seen)),(date(y,6,22),date(y,8,30),70))

    def test_official_rmm_values(self):
        for d,x in [("1979-06-01",(-1.92933,-.18068001)),("1994-07-01",(-.51495999,-.0584671982)),
                    ("2007-08-15",(-.33334976,-.83315289))]:
            np.testing.assert_allclose(self.r[date.fromisoformat(d)],x,atol=1e-12,rtol=0)

    def test_missing_abstains_entire_summer(self):
        missing=self.r.copy()
        del missing[date(1994,6,2)]
        r,n=h.summer_rows(missing,self.t,1994)
        self.assertEqual((len(r),n),(0,1))

    def test_unavailable_data_does_not_change_input(self):
        d=date(1994,6,22); altered=self.r.copy(); t2=self.t.copy()
        for j in range(-14,7):
            altered[d+j*h.D]=(-99.,99.);t2[d+j*h.D]=-99.
        q,_=h.summer_rows(altered,t2,1994)
        prior=self.s[1994][0]; altered_row=q[0]
        for k in ["recent_warm_fraction","rmm1_mean","rmm2_mean"]:
            self.assertEqual(prior[k],altered_row[k])
        tx=sum((self.s[y] for y in range(1979,1994)),[])
        f=h.forecast(tx,[prior],"season_local_mjo","quadratic")
        g=h.forecast(tx,[altered_row],"season_local_mjo","quadratic")
        np.testing.assert_array_equal(f,g)

    def test_whole_summers_only_and_minimum(self):
        x=sum((self.s[y] for y in range(1979,1993)),[])
        with self.assertRaises(ValueError): h.forecast(x,self.s[1994],"season","quadratic")
        with self.assertRaises(ValueError): h.forecast(x+self.s[1994],self.s[1994],"climate","quadratic")

    def test_individual_night_brier(self):
        for p in [.12,.54,.98]:
            for k in range(8):
                y=np.array([1]*k+[0]*(7-k))
                self.assertAlmostEqual(float(h.brier(k,p)),float(np.mean((y-p)**2)),places=13)
                self.assertAlmostEqual(float(h.brier(k,p)),(p-k/7.)**2+(k/7.)*(1-k/7.),places=13)

    def test_fit_score_equations_expanded_nights(self):
        # Independently check the optimum from summed individual-night likelihood.
        tr=sum((self.s[y] for y in range(1979,1994)),[])
        raw=h.design(tr,"season_local_mjo","quadratic")
        x=np.column_stack((np.ones(len(raw)),(raw-raw.mean(0))/raw.std(0)))
        k=np.array([a["warm_nights"] for a in tr])
        b=h.fitlog(x,k,np.full(len(k),7.),.01)
        X=np.repeat(x,7,axis=0)
        obs=np.array([int(a) for r in tr for a in r["observed_sequence"]])
        g=X.T@(1/(1+np.exp(-X@b))-obs)+.01*np.r_[0,b[1:]]
        self.assertLess(np.max(abs(g)),1e-6)

    def test_serial_blocks(self):
        for b in (1,2,3):
            idx=h.block_idx(14,b,25)
            self.assertEqual(idx.shape,(25,14))
            for j in range(0,14-b+1,b):
                self.assertTrue(np.all(np.diff(idx[:,j:j+b],axis=1)%14==1))


if __name__=="__main__": unittest.main()
