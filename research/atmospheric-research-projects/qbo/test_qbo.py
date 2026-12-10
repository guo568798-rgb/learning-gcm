import hashlib
import unittest
import numpy as np
from study import ROOT,PRESS,read,events,pair,direct,feature,stamp
from robustness import analog
from vertical_resolution import profile,LEVELS

class QBOChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.w,cls.q,cls.r=read()

    def test_official_data_and_flags(self):
        b=b"".join(row.rstrip()+b"\n" for f in sorted((ROOT/"data").glob("*.dat")) for row in f.read_bytes().splitlines())
        self.assertEqual(hashlib.sha256(b).hexdigest(),"d916c46cb4bfe0f4379035393dff2a54a35ad1d455f8807b56980c7b6dba5661")
        self.assertEqual(self.w.shape,(600,7))
        np.testing.assert_allclose(self.w[0],[2.4,9.9,13.8,12.9,10.6,6.,-8.])
        np.testing.assert_allclose(self.w[-1],[2.1,-13.2,-25.7,-29.7,-29.2,7.2,19.5])
        self.assertEqual(self.q[0].tolist(),["","","","","7","0","0"])
        self.assertEqual(int((self.q[:,PRESS.index(30)]!="").sum()),0)

    def test_phase_excludes_initial_state_and_brief_blip(self):
        w=np.r_[np.ones(5)*-10,np.ones(2)*3,np.zeros(4),np.ones(5)*10,np.ones(5)*-10]
        self.assertEqual(events(w),[(11,1),(16,-1)])

    def test_secondary_profile_product(self):
        hi=profile()
        self.assertEqual(hi.shape,(468,14))
        z=hi[:,[LEVELS.index(p) for p in PRESS]]-self.w[132:]
        ii,jj=np.where(abs(z)>1e-8)
        self.assertEqual([(stamp(int(i)+132),PRESS[j]) for i,j in zip(ii,jj)],[("2010-04",30)])
        self.assertAlmostEqual(z[ii[0],jj[0]],-.1,places=12)

    def test_months_and_pair_sign(self):
        self.assertEqual(stamp(0),"1976-01");self.assertEqual(stamp(599),"2025-12")
        self.assertEqual(pair([5,33,61],[2,30,58]),((5,2),(33,30),(61,58)))
        self.assertEqual(pair([5,33,61],[10,38,66]),((5,10),(33,38),(61,66)))
        self.assertEqual(pair([5,33],[10,12]),((5,10),))

    def test_no_future_information(self):
        for h in (3,6):
            t=350; pert=self.w.copy();pert[t+1:]=np.random.default_rng(314+h).normal(100,20,pert[t+1:].shape)
            for m in ("persistence","season","lower_ar","lower_plus_upper"):
                self.assertAlmostEqual(direct(self.w,t,h,m),direct(pert,t,h,m),places=12)
            self.assertAlmostEqual(analog(self.w,t,h,True),analog(pert,t,h,True),places=12)

    def test_feature_times_and_model_nesting(self):
        t=322;h=3;lo=feature(self.w,t,h,"lower_ar");rich=feature(self.w,t,h,"lower_plus_upper")
        self.assertEqual(lo,rich[:-3])
        self.assertEqual(rich[-3:],[self.w[t-j,3] for j in (0,3,6)])
        self.assertEqual(lo[-1],self.w[t-24,1])

    def test_signal_and_phase_proxy(self):
        t=np.arange(720);u=np.sin(2*np.pi*t/28);v=np.sin(2*np.pi*(t-6)/28)
        l=[np.corrcoef(u[:-i],v[i:])[0,1] for i in range(1,13)]
        self.assertEqual(1+int(np.argmax(l)),6)
        self.assertTrue(all(abs((j-i)-6)<=1 for i,j in pair(
            [i for i,s in events(10*u) if s>0],[i for i,s in events(10*v) if s>0])))

if __name__=="__main__": unittest.main()
