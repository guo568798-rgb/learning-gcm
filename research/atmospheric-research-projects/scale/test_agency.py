from unittest import TestCase,main
from math import pi
from itertools import combinations
import csv, hashlib
import agency_scale as s

class TestAgency(TestCase):
    def test_geodesy(self):
        self.assertEqual(s.distance((0,0),(0,0)),0)
        self.assertAlmostEqual(s.distance((0,179),(0,-179)),s.R*pi/90,8)
        self.assertAlmostEqual(s.distance((0,0),(0,180)),s.R*pi,7)
        self.assertEqual(s.nearest_grid((25,125),2.5),(0.,25.,125.))
        est=s.nearest_grid((38.8,129.7),2.5)[0]
        brute=min(s.distance((38.8,129.7),(lat*2.5,lon*2.5)) for lat in range(-36,37) for lon in range(144))
        self.assertAlmostEqual(est,brute,8)
    def test_raw_and_position_flags(self):
        raw=(s.ROOT/"ibtracs_maysak_source.tsv").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),"2727f1f0391c12c438ba4e9c94af0b87af8fe6152d341ac145738fe31cf8f490")
        rows=s.read()
        self.assertEqual(len(rows),189)
        self.assertEqual(set(r["flag"] for r in rows),{"O"})
        self.assertEqual(len({(r["utc"],r["agency"]) for r in rows}),189)
        self.assertEqual([r["source_line"] for r in rows if r["agency"]=="TOKYO" and r["utc"] in s.TARGETS],[211,219,227])
        self.assertEqual([s.pos(r) for r in rows if r["agency"]=="TOKYO" and r["utc"] in s.TARGETS],
                         [(26.9,126.0),(30.5,126.7),(38.8,129.7)])
    def test_summaries(self):
        pp,ww,ss=s.analyze(s.read())
        self.assertEqual(len(pp),282);self.assertEqual(len(ss),75)
        w=[a for a in ww if a["utc"] in s.TARGETS]
        self.assertEqual([round(a["diameter_km"],2) for a in w],[19.83,30.83,54.61])
        self.assertEqual([a["pressure_span_hpa"] for a in w],[15.,15.,10.])
        self.assertTrue(all(a["pairs"]==10 for a in w))
        self.assertTrue(all(a["diameter_km"]==0 for a in ww if a["utc"] in ("2020-09-01 06:00","2020-09-01 12:00")))
    def test_reference_choice_triangle_bound(self):
        f=s.ROOT.parent/"maysak"/"results"/"primary.csv"
        if not f.is_file():self.skipTest("Adjacent coarse-grid case not packaged")
        rows=s.read(); _,ww,_=s.analyze(rows)
        diam={a["utc"]:a["diameter_km"] for a in ww};scores=s.cross_scores(rows,f)
        self.assertGreater(len(scores),0)
        for r in scores:self.assertLessEqual(r["max_km"]-r["min_km"],diam[r["utc"]]+1e-8)
        era=[a for a in scores if a["source"]=="ERA5" and a["criterion"]=="vorticity"]
        self.assertEqual([round(a["min_km"]) for a in era],[307,237,270])

if __name__=="__main__":main()
