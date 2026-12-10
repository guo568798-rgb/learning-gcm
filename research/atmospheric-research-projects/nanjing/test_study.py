from unittest import TestCase,main
import numpy as np
from analyze import NJ,HF,ROOT,decode,summer,read_station,accepted,fit,longest_run,event_bounds
from verify_source import cut

class TestStation(TestCase):
    def setUp(self):
        self.nj=read_station(NJ)

    def test_fixed_width_values_and_flags(self):
        raw="CHM00058238195606TMAX"+"  350 QS"+"-9999   "*30
        key,cells=decode(raw,NJ[0])
        self.assertEqual(key,(1956,6,"TMAX")); self.assertEqual(cells[0],(350," ","Q","S"))
        self.assertFalse(accepted(cells[0]));self.assertFalse(accepted(cells[1]))
        with self.assertRaises(ValueError):decode(raw[:-1],NJ[0])
    def test_thresholds_and_pair_filter(self):
        test={(2000,m,el):[(v," "," ","s")]*(30 if m==6 else 31)
              for m in (6,7,8) for el,v in [("TMAX",350),("TMIN",250)]}
        s,d=summer(2000,test)
        self.assertEqual([s[k] for k in ("full_summer","hot_days","warm_nights","joint_days","warm_longest_run")],[1,92,92,92,92])
        test[(2000,7,"TMAX")][0]=(349," ","Q","s")
        test[(2000,7,"TMAX")][1]=(249," "," ","s")
        s,d=summer(2000,test)
        self.assertEqual((s["valid_pairs"],s["quality_rejected"],s["inverted"],s["hot_days"]),(90,1,1,None))
        self.assertEqual(longest_run([True,True,False,True]),2)
    def test_archive_coverage_and_joint_identities(self):
        for y in range(1951,2026):
            s,d=summer(y,self.nj)
            self.assertEqual(len(d),92)
            self.assertEqual(s["full_summer"],int(y<=2012))
            if s["full_summer"]:
                self.assertEqual(s["joint_days"]+s["warm_only"],s["warm_nights"])
                self.assertEqual(s["joint_days"]+s["hot_only"]+s["warm_only"]+s["neither"],92)
    def test_normalization_and_hash(self):
        import hashlib
        for spec in (NJ,HF):
            raw=(ROOT/"data"/spec[1]).read_bytes()
            self.assertEqual(cut(raw,spec),raw)
        self.assertEqual(hashlib.sha256((ROOT/"data"/NJ[1]).read_bytes()).hexdigest(),
                         "04b3b173b8ca4b385c0c8473d7e610ead11e989323f8393084cf259e34b8b466")
        self.assertEqual(hashlib.sha256((ROOT/"data"/HF[1]).read_bytes()).hexdigest(),
                         "ccf2b60549046bf6eb1163d0ab89555d176151aa093e235f5fb09c4e062381db")
    def test_incomplete_season_can_bound_counts(self):
        d=[{"tx_C":tx,"tn_C":tn} for tx,tn in [(None,None),(36,None),(None,24),(36,25),(31,20)]]
        b=event_bounds(d)
        self.assertEqual(b,{"hot_days":(2,4),"warm_nights":(1,3),"joint_days":(1,3)})
        d=[{"tx_C":None,"tn_C":36},{"tx_C":24,"tn_C":None}]
        self.assertEqual(event_bounds(d),{k:(1,1) for k in b})
    def test_paired_resampling_and_synthetic_trend(self):
        x=np.arange(1960,2000);linear=1.2*(x-x.mean())/10
        s,lo,hi,sen=fit(x,linear,3,150)
        for q in (s,lo,hi,sen):np.testing.assert_allclose(q,1.2)
        r=linear+np.sin(x); a=fit(x,np.stack((r,2*r,r-2*r),axis=1),5,301)
        for q in (a[0],a[3]): self.assertAlmostEqual(q[2],q[0]-q[1])
        self.assertAlmostEqual(a[1][2],-a[2][0]);self.assertAlmostEqual(a[2][1],2*a[2][0])
        with self.assertRaises(ValueError):fit(np.delete(x,12),np.delete(r,12),5,150)

if __name__=="__main__":main()
