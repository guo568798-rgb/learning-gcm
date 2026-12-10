from datetime import datetime,timedelta
from pathlib import Path
import unittest
import numpy as np
from track import (DATA,Fix,Storm,log_xy,destination,dist,training_mask,ridge,
                   paired_stat,parse,encode_origins,R)

class TrackTests(unittest.TestCase):
    def test_dateline_round_trip(self):
        la=np.array([22.,37.,15.,0.]);lo=np.array([179.9,125.,141.,0.])
        yl=np.array([23.,33.,15.,0.]);yo=np.array([-178.5,137.,141.,90.])
        xy=log_xy(la,lo,yl,yo);p,q=destination(la,lo,xy)
        np.testing.assert_allclose(p,yl,atol=1e-11)
        np.testing.assert_allclose((q-yo+180)%360-180,0.,atol=1e-11)
        np.testing.assert_allclose(np.linalg.norm(xy,axis=1),dist(la,lo,yl,yo),rtol=1e-12,atol=1e-10)
        self.assertAlmostEqual(float(dist(0,0,0,90)),np.pi*R/2,places=9)

    def test_great_circle_extrapolates_terminal_bearing(self):
        origin=(34.,146.);motion=np.array([150.,220.])
        past=destination(*origin,-motion)
        y=-log_xy(*origin,*past)
        future=destination(*origin,2*y)
        self.assertAlmostEqual(float(dist(*origin,*future)),2*np.linalg.norm(motion),places=8)
        np.testing.assert_allclose(y,motion,atol=1e-10)

    def test_temporal_cutoff_filters_labels_and_whole_storms(self):
        years=np.array([1998,1999,1999,2000,2001])
        labels=np.array(['1998-06-01','1999-12-31','2000-01-01','2000-06-01','2001-04-05'],dtype='datetime64[h]')
        self.assertEqual(training_mask(years,labels,2000).tolist(),[True,True,False,False,False])

    def test_six_hour_path_and_posttropical_filter(self):
        t=datetime(2010,8,2)
        def one(removed=None,grades=None):
            pts={}
            for h in range(-12,79,6):
                if h==removed:continue
                time=t+timedelta(hours=h)
                pts[time]=Fix(time,(grades or {}).get(h,5),18.,135.)
            return Storm('1009','SYNTHETIC',pts,2010)
        def targets(s):
            rows,_=encode_origins([s])
            return next((set(r[-1]) for r in rows if r[1]==t),set())
        self.assertEqual(targets(one()),{12,24,48,72})
        self.assertEqual(targets(one(removed=36)),{12,24})
        self.assertEqual(targets(one(grades={30:6})),{12,24})
        self.assertEqual(targets(one(grades={0:2})),set())
        self.assertEqual(targets(one(removed=-6)),set())

    def test_future_fixes_not_predictor_inputs(self):
        now=datetime(2020,8,2)
        def make(offset):
            pts={now+timedelta(hours=h):Fix(now+timedelta(hours=h),5,15.+(offset if h>0 else 0),130.+h/12)
                 for h in range(-12,75,6)}
            return Storm('2009','SYNTHETIC',pts,2020)
        a=next(r for r in encode_origins([make(0)])[0] if r[1]==now)
        b=next(r for r in encode_origins([make(7)])[0] if r[1]==now)
        self.assertEqual(a[1:5],b[1:5]); self.assertNotEqual(a[-1][24],b[-1][24])

    def test_no_test_set_scaling(self):
        rng=np.random.default_rng(75);X=rng.normal(size=(80,4));Y=rng.normal(size=(80,2))
        k=np.array([[2.,0.5,0.4,1.]])
        np.testing.assert_allclose(ridge(X,Y,k)[0],ridge(X,Y,np.vstack([k,1e9*k]))[0],atol=1e-12)

    def test_group_bootstrap_paired(self):
        s=np.array(['A','A','B','C','C']);base=np.array([4.,5.,6.,7.,8.])
        delta,ci=paired_stat(base+3,base,s,repeat=200)
        self.assertEqual(delta,3);self.assertEqual(ci,[3,3])

    def test_along_cross_signs_and_undefined_direction(self):
        from verify_geometry import components
        a=np.array
        # Motion due north from equator. East lies to the right. Second case is stationary.
        along,cross,error=components((a([0.,0.]),a([0.,0.])),(a([10.,0.]),a([0.,0.])),
                                     (a([8.,1.]),a([1.,0.])))
        self.assertLess(along[0],0.);self.assertGreater(cross[0],0.)
        self.assertTrue(np.isnan(along[1]) and np.isnan(cross[1]))
        np.testing.assert_allclose(error,dist(a([10.,0.]),a([0.,0.]),a([8.,1.]),a([1.,0.])),atol=1e-10)

    @unittest.skipUnless(DATA.exists(),'needs archived text')
    def test_maysak_known_fix(self):
        s=next(st for st in parse(DATA) if st.sid=='2009' and st.first_year==2020)
        self.assertEqual(s.name,'MAYSAK')
        fix=s.points[datetime(2020,9,1)]
        self.assertEqual((fix.grade,fix.lat,fix.lon),(5,26.9,126.0))

if __name__=='__main__':unittest.main()
