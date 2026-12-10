from unittest import TestCase,main
import hashlib
import numpy as np
import parcel as p

class TestParcel(TestCase):
    def test_original_bytes_and_missing_values(self):
        for name,sha,shape in [("Nanjing","a29260cd23df1cb7e6b212a838aca51e3a1dc693",52),
                               ("Norman","bde30fa95f5f9c16311e22b88c34d7c1b3543159",70)]:
            data=(p.ROOT/p.FILES[name]).read_bytes()
            self.assertEqual(hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest(),sha)
            self.assertEqual(len(p.read(name)),shape)
        self.assertEqual(np.isnan(p.read("Nanjing")[:,3]).sum(),4)
    def test_dry_saturation_and_moist_reference(self):
        p0,t0=998.,305.55;rs=p.mix(p0,298.55)
        x=p.lcl(p0,t0,rs)
        self.assertAlmostEqual(p.mix(p0*np.exp(-x),t0*np.exp(-p.K*x)),rs,9)
        self.assertEqual(p.lcl(p0,t0,p.mix(p0,t0)),0.)
        for q,ref in [(850,.99635104),(700,-8.88958079),(500,-28.38862857),
                       (300,-60.12003999),(200,-83.34321585)]:
            self.assertLess(abs(p.moist(925,278.15,q)-273.15-ref),.02)
    def test_closed_triangle_and_open_column(self):
        x=np.arange(5.);d=np.array([-1.,0,2.,0,-1.])
        a=p.energy(x,d,0.)
        self.assertEqual(a["status"],"closed");self.assertAlmostEqual(a["cape"],p.RD*2)
        self.assertAlmostEqual(a["cin"],-.5*p.RD);self.assertEqual((a["lfc"],a["el"]),(1,3))
        b=p.energy(x[:3],d[:3],0.)
        self.assertEqual(b["status"],"open_top");self.assertIsNone(b["el"]);self.assertAlmostEqual(b["cape"],p.RD)
        c=p.energy(x,-np.ones(5),.5)
        self.assertEqual(c["cape"],0);self.assertIsNone(c["lfc"]);self.assertIsNone(c["cin"])
    def test_lcl_and_separated_lobes(self):
        a=p.energy(np.arange(6.),np.array([-1.,1.,-1.,3.,2.,-1.]),.6)
        self.assertEqual(a["lobes"],2);self.assertAlmostEqual(a["lfc"],.6)
        self.assertGreater(a["main_lfc"],a["lfc"]);self.assertLess(a["cin_to_main"],a["cin"])
        self.assertLess(a["cape_signed"],a["cape"])
    def test_norman_published_reference_and_native_sampling(self):
        obs=p.read("Norman")
        s,_=p.diagnose(obs);t,_=p.diagnose(obs,virtual=False)
        self.assertLess(abs(s["CAPE_Jkg"]-3297.18)/3297.18,.01)
        self.assertLess(abs(s["CIN_Jkg"]+128.3),1.)
        self.assertLess(abs(s["LCL_hpa"]-949),.5);self.assertLess(abs(t["LFC_hpa"]-735.84),.8)
        self.assertLess(abs(t["EL_hpa"]-194.83),.5)
    def test_nanjing_missing_humidity_bounds_and_convergence(self):
        obs=p.read("Nanjing")
        d,_=p.diagnose(obs,"native","dry");s,_=p.diagnose(obs,"native","saturated")
        strict,_=p.diagnose(obs,"native","strict");half,_=p.diagnose(obs,dx=.001)
        self.assertGreater(d["CAPE_Jkg"],s["CAPE_Jkg"])
        self.assertLess(d["CAPE_Jkg"]-s["CAPE_Jkg"],1.)
        self.assertEqual(strict["status"],"open_top");self.assertIsNone(strict["EL_hpa"])
        self.assertLess(strict["CAPE_Jkg"],s["CAPE_Jkg"])
        self.assertLess(abs(half["CAPE_Jkg"]-d["CAPE_Jkg"]),.01)

if __name__=="__main__":main()
