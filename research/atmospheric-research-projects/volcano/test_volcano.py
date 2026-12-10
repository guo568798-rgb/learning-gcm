import csv
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import study
import layers
import checks


class EventTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.d=study.read()

    def test_month_alignment_and_scale(self):
        d=self.d;t=d["t"]
        self.assertEqual(len(t),744)
        self.assertEqual(study.ym(t[0]),"1950-01");self.assertEqual(study.ym(t[-1]),"2011-12")
        self.assertTrue(np.all(np.diff(t)==1))
        i=np.flatnonzero(t==study.EVENT+8).item()
        self.assertAlmostEqual(d["aod"][i],.1494)
        self.assertAlmostEqual(d["temperature"][i],.40)
        self.assertAlmostEqual(d["temperature"][np.flatnonzero(t==study.EVENT+15).item()],-.01)

    def test_raw_inputs_validated_before_use(self):
        with tempfile.TemporaryDirectory() as a:
            p=Path(a)/'x'
            p.write_text("1990 "+" ".join(["1"]*11)+"\n",encoding="utf-8")
            with self.assertRaises(ValueError):study.annual(p,1,-4)
            p.write_text("1990 "+" ".join(["1"]*11+["****"])+"\n",encoding="utf-8")
            with self.assertRaises(ValueError):study.annual(p,.01,-4)

    def test_window_excludes_eruption_month(self):
        t=self.d["t"]; e=study.EVENT
        base=study.window(t,e,-24,-1);post=study.window(t,e,6,17)
        self.assertEqual(base.sum(),24);self.assertEqual(post.sum(),12)
        self.assertFalse(np.any((base|post)&(t==e)))
        self.assertEqual(study.ym(t[post][0]),"1991-12")
        self.assertEqual(study.ym(t[post][-1]),"1992-11")

    def test_lag_and_rolling_exposure(self):
        z=study.lagged(np.arange(6.),3)
        self.assertTrue(np.isnan(z[:3]).all());np.testing.assert_equal(z[3:],[0,1,2])
        a=np.zeros(40);a[18]=.1
        q=study.quiet({"aod":a})
        self.assertFalse(q[18:31].any());self.assertTrue(q[31]);self.assertFalse(q[:12].any())

    def test_no_response_temperatures_enter_model(self):
        d=self.d;t=d["t"];res,p,ms,b=study.fit(d)
        e=study.window(t,study.EVENT,6,17)
        self.assertFalse(ms[e].any()); self.assertFalse(np.any(ms&study.window(t,study.EVENT,-24,36)))
        new={**d,"temperature":d["temperature"]+e*.5}
        r2,p2,_,_=study.fit(new)
        np.testing.assert_allclose(p,p2,equal_nan=True)
        self.assertAlmostEqual(study.contrast(r2,t)-study.contrast(res,t),.5,places=12)

    def test_effect_decomposition(self):
        d=self.d;t=d["t"];r,p,_,_=study.fit(d)
        self.assertAlmostEqual(study.contrast(r,t)+study.contrast(p,t),study.contrast(d["temperature"],t))
        self.assertAlmostEqual(study.contrast(d["temperature"],t),-.16625)

    def test_placebo_windows_are_quiet_and_held_out(self):
        d=self.d;t=d["t"]; anchors=study.placebo_anchors(d)
        self.assertEqual(len(anchors),20)
        for a in anchors:
            ix=study.window(t,a,-24,24)
            self.assertEqual(a%12,5);self.assertEqual(ix.sum(),49)
            self.assertLess(d["aod"][ix].max(),.025)
            self.assertFalse(np.any(ix&study.window(t,study.EVENT,-24,24)))
            _,_,training,_=study.fit(d,a)
            self.assertFalse(np.any(training&study.window(t,a,-24,36)))

    def test_constant_offsets_cancel(self):
        x=self.d["temperature"];t=self.d["t"]
        self.assertAlmostEqual(study.contrast(x,t),study.contrast(x+10.,t),places=12)

    def test_centered_mean_keeps_center(self):
        a=np.arange(11.);smooth=study.rm5(a)
        np.testing.assert_allclose(smooth[2:-2],a[2:-2])
        self.assertTrue(np.isnan(smooth[[0,1,-1,-2]]).all())

    def test_layer_common_latitude_check(self):
        t=np.arange(1979*12,2012*12)
        lo=layers.load_rss("TLT"); hi=layers.load_rss("TLS")
        self.assertEqual((len(lo),len(hi)),(396,396))
        self.assertAlmostEqual(study.contrast(lo[:,1],t),-.03)
        self.assertAlmostEqual(study.contrast(hi[:,1],t),.6870416666666667)

    def test_outputs_and_vectors(self):
        s=json.loads((study.OUT/"summary.json").read_text())
        self.assertEqual(s["aod_peak_month"],"1992-02");self.assertAlmostEqual(s["residual_contrast_degC"],-.29134151)
        for f in ["pinatubo-timeline.svg","placebos-and-layers.svg"]:
            self.assertTrue(ET.parse(study.OUT/f).getroot().tag.endswith("svg"))


if __name__=="__main__":unittest.main()
