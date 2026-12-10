import csv,hashlib,json,unittest
import numpy as np
from track import BASE, RDRY, candidates,distance,link,p_reduced,vorticity
from steering import move,pressure_weights,annulus
from subgrid import vertex

class Methods(unittest.TestCase):
    def test_zero_and_dateline(self):
        self.assertEqual(distance(20.,126.,20.,126.),0)
        self.assertAlmostEqual(distance(0.,179.,0.,-179.),222.39016,3)
        self.assertEqual(move(0,180,0,0,3600),(0.,180.))
    def test_resting_hydrostatic_column(self):
        phi=np.arange(12.).reshape(3,4)*1000
        np.testing.assert_allclose(p_reduced(100000*np.exp(-phi/(RDRY*290.)),phi,290.),1000.)
    def test_solid_body_rotation(self):
        p=np.linspace(18,48,81);lon=np.arange(110.,135.)
        u=10*np.cos(np.deg2rad(p))[:,None]*np.ones_like(lon);v=np.zeros_like(u)
        w=vorticity(u,v,p,lon)
        np.testing.assert_allclose(w[1:-1,10],20*np.sin(np.deg2rad(p[1:-1]))/6371008.8,rtol=5e-5)
    def test_tracker_gap_no_restart(self):
        p=(26.9,126.,1000.,2.)
        self.assertEqual(link([[p],[],[p]],[0,6,12]),[p,None,None])
    def test_all_neighbours_required(self):
        y=np.array([20,25,30.]);x=np.array([115,120,125.]);a=np.full((3,3),1000.);a[1,1]=997.
        self.assertEqual(len(candidates(a,y,x,"pressure",2)),1)
        a[0,0]=997.5;self.assertEqual(candidates(a,y,x,"pressure",1),[])
        a[0,0]=np.nan;self.assertEqual(candidates(a,y,x,"pressure",0),[])
    def test_parabolic_vertex_and_reject_saddle(self):
        y=np.array([20.,23,26]);x=np.array([120.,125,130])
        xx,yy=np.meshgrid(x,y)
        np.testing.assert_allclose(vertex(7-(xx-125.7)**2-(yy-23.6)**2,y,x,1,1),(23.6,125.7),atol=1e-10)
        self.assertIsNone(vertex((xx-125.7)**2-(yy-23.6)**2,y,x,1,1))
    def test_layer_weights(self):
        weights=pressure_weights([850,700,500,300])
        self.assertAlmostEqual(weights.sum(),1.)
        self.assertAlmostEqual(np.dot(weights,[850.,700.,500.,300.]),575.)
    def test_instrumented_archives(self):
        for name in ("direct","nudged"):
            p=BASE/"data"/(name+".npz");meta=json.loads(p.with_suffix(".json").read_text())
            self.assertEqual(meta["output_sha256"],hashlib.sha256(p.read_bytes()).hexdigest())
            with np.load(p) as d:
                self.assertEqual(d["u_layer_model"].shape[:2],(9,4))
                np.testing.assert_allclose(d["u_model"],d["u_layer_model"][:,0],equal_nan=True)
                self.assertTrue(np.isfinite(d["ps_model"]).all())
                mask=np.ones_like(d["u_model"][0])
                for u,v in [(0.,5.),(-7.,4.)]:
                    a,b,n=annulus(d["latitude"],d["longitude"],mask*u,mask*v,(25.,126.),500,1500)
                    np.testing.assert_allclose((a,b),(u,v),atol=1e-12);self.assertGreaterEqual(n,4)
    def test_primary_outcomes(self):
        with (BASE/"results"/"primary.csv").open() as f:
            rows=list(csv.DictReader(f))
        r=[r for r in rows if r['source']=='GCM_direct' and r['lead_h']=='48']
        self.assertEqual(sorted((a["criterion"],a["found"]) for a in r),[("pressure","0"),("vorticity","1")])
        self.assertAlmostEqual(float(next(a for a in r if a["found"]=="1")['distance_to_best_km']),1074.957,2)
    def test_future_state_does_not_change_first_steering_step(self):
        from steering import step_trajectory
        with np.load(BASE/"data/direct.npz") as d:
            data={k:d[k].copy() for k in d.files}
        a=step_trajectory(data,"model",[850,700,500,300],500,1500,"latest")
        data["v_layer_model"][1:]+=5.
        b=step_trajectory(data,"model",[850,700,500,300],500,1500,"latest")
        np.testing.assert_allclose(a[1][1:3],b[1][1:3]);self.assertNotEqual(a[2][1],b[2][1])
if __name__=="__main__":unittest.main()
