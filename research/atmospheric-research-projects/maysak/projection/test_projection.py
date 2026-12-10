import csv,json,unittest
import numpy as np
from audit import HERE,Project,gap
class Projections(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(HERE/"coarse_fields.npz") as f:cls.d={k:f[k] for k in f.files}
    def test_projector_idempotent_and_preserves_constant(self):
        lat,lon=self.d["latitude"],self.d["longitude"];p=Project(lat,lon,16)
        a=np.random.default_rng(119).normal(size=(len(lat),len(lon)))
        np.testing.assert_allclose(p(p(a)),p(a),atol=8e-13)
        np.testing.assert_allclose(p(np.ones_like(a)),1.,atol=1e-13)
    def test_weighted_orthogonal_projection(self):
        d=self.d;p=Project(d["latitude"],d["longitude"],19);w=p.weights[:,None]
        r=np.random.default_rng(97);a,b=r.normal(size=(2,*d["phi"].shape))
        self.assertLess(abs(np.sum(w*a*p(b))-np.sum(w*p(a)*b)),1e-10)
    def test_two_real_core_fields(self):
        d=self.d;p=Project(d["latitude"],d["longitude"],21)
        np.testing.assert_allclose(p(d["ps"]),d["ps_upstream_t21"],rtol=0,atol=2e-7)
        np.testing.assert_allclose(p(d["phi"]),d["phi_upstream_t21"],rtol=0,atol=2e-7)
    def test_evaluated_ordering(self):
        with (HERE/"factorial.csv").open() as f:
            r={a["path"]:float(a["min_8neighbour_rise_hpa"]) for a in csv.DictReader(f)
               if a["lead_h"]=="0" and a["cut"]=="21" and a["Tref_K"]=="290.0"}
        self.assertGreater(r["unfiltered"],3.)
        self.assertLess(r["both_before"],0.)
        self.assertGreater(r["after_reduction"],1.)
    def test_linear_limit_and_noncommutation(self):
        d=self.d;p=Project(d["latitude"],d["longitude"],16);ps=d["ps"][0]
        np.testing.assert_allclose(p(ps)*1.5,p(ps*1.5),atol=5e-8,rtol=0)
        surf=np.exp(d["phi"]/(287.05*290))
        self.assertGreater(np.max(np.abs(p(ps)*np.exp(p(d["phi"])/(287.05*290))-p(ps*surf))),50.)
if __name__=="__main__":unittest.main()
