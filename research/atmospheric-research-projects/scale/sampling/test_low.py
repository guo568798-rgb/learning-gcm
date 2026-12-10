import unittest
import numpy as np
import low as m

class SamplingTest(unittest.TestCase):
    def test_exact_integral(self):
        errors=m.quadrature_audit()
        self.assertEqual(len(errors),9)
        self.assertLess(max(r["max_abs_pressure_error_hpa"] for r in errors),1e-9)
    def test_full_field_local_minimum(self):
        for h in m.WIDTHS:
            x,p=m.center(h,.006);a=np.log(2)/h**2
            self.assertLess(x,0)
            self.assertAlmostEqual(2*m.DEPTH*a*x*np.exp(-a*x*x)+.006,0,12)
            self.assertGreater(2*m.DEPTH*a*np.exp(-a*x*x)*(1-2*a*x*x),0)
            self.assertAlmostEqual(p,m.P0+.006*x-m.DEPTH*np.exp(-a*x*x),12)
    def test_strict_tie_and_zero_season(self):
        ph=np.array([[.5,0],[0,0],[-.5,0]])
        x,y,p,rf=m.sample(ph,.5,60,0.,"point");dx,dy=m.steps(.5)
        out=m.detect(x,y,p,0.,dx,dy,0.,m.P0-m.DEPTH)
        np.testing.assert_array_equal(out["found"],[False,True,False])
        self.assertAlmostEqual(out["raw"][1],0.)
        for tilt in (0.,.006):
            x,y,p,_=m.sample(ph,2.5,150,tilt,"area",depth=0)
            r=m.detect(x,y,p,0.,*m.steps(2.5),0.,m.P0)
            self.assertFalse(r["found"].any())
            self.assertIsNone(m.summarize(r,rf)["raw_med_km"])
    def test_quadratic_cross_term(self):
        x,y=m.QX,m.QY
        z=991+2*(x-.2)**2+3*(y+.22)**2+.7*(x-.2)*(y+.22)
        u,v,ok=m.vertex(z[None,:,:])
        self.assertTrue(ok[0]);self.assertAlmostEqual(u[0],.2);self.assertAlmostEqual(v[0],-.22)
        self.assertFalse(m.vertex((-z)[None,:,:])[2][0])
        self.assertFalse(m.vertex(((x-.8)**2+y*y)[None,:,:])[2][0])
    def test_broad_profile_cap(self):
        dx,dy=m.steps(.5);h=300.
        cap=m.DEPTH*(1-2**(-(dx/h)**2))
        self.assertLess(cap,1.)
        ph=np.random.default_rng(115).uniform(-.5,.5,(127,2))
        x,y,p,_=m.sample(ph,.5,h,0.,"point")
        self.assertTrue(m.detect(x,y,p,0.,dx,dy,0.,965.)["found"].all())
        self.assertFalse(m.detect(x,y,p,1.,dx,dy,0.,965.)["found"].any())
    def test_larger_local_search_box(self):
        ph=np.random.default_rng(77).uniform(-.5,.5,(50,2))
        for g in m.GRIDS:
            for h in m.WIDTHS:
                for t in m.TILTS:
                    for mode in ("point","area"):
                        results=[]
                        for size in (3,5):
                            x,y,p,_=m.sample(ph,g,h,t,mode,extent=size)
                            results.append(m.detect(x,y,p,1.,*m.steps(g),*m.center(h,t)))
                        ra,rb=results;np.testing.assert_array_equal(ra["found"],rb["found"])
                        f=ra["found"];np.testing.assert_array_equal(ra["x"][f],rb["x"][f])
                        np.testing.assert_array_equal(ra["y"][f],rb["y"][f])
    def test_dimensionless_scale_and_success_denominator(self):
        ph=np.random.default_rng(15).uniform(-.5,.5,(100,2))
        x,y,p,rf=m.sample(ph,.5,60,0.,"area")
        x2,y2,p2,_=m.sample(ph,2.5,300,0.,"area")
        np.testing.assert_allclose(p,p2,atol=5e-13,rtol=0)
        d=m.detect(x,y,p,1.,*m.steps(.5),0.,965.)
        s=m.summarize(d,rf)
        self.assertLessEqual(s["end_to_end_within_100km"],s["detected_frac"])

if __name__=="__main__":unittest.main()
