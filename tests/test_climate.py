from contextlib import redirect_stdout
from dataclasses import fields
from io import StringIO
import tempfile
from pathlib import Path
import unittest

import numpy as np

from learning_gcm.climate import ClimateModel
from learning_gcm.experiments import Forcing, main
from learning_gcm.solar import ModelClock


class CoupledTests(unittest.TestCase):
    def compare_states(self, a, b):
        self.assertEqual(a.steps, b.steps)
        np.testing.assert_array_equal(a.atmosphere,b.atmosphere)
        np.testing.assert_array_equal(a.previous,b.previous)
        for field in fields(a.surface):
            np.testing.assert_array_equal(getattr(a.surface,field.name), getattr(b.surface,field.name))

    def test_history_and_all_surface_fields(self):
        for scheme in ("split","leapfrog"):
            m = ClimateModel(truncation=3,levels=3,dt=600,scheme=scheme)
            s,_ = m.advance(m.initial())
            with tempfile.TemporaryDirectory() as d:
                path = Path(d)/"initial.npz"
                m.save(path,s)
                restored, r = ClimateModel.load(path)
                for _ in range(4):
                    s, ds = m.advance(s)
                    r, dr = restored.advance(r)
                    self.assertEqual(ds,dr)
                self.compare_states(s,r)

    def test_forcing_and_restart_from_cli(self):
        clock = ModelClock("2000-01-01","360_day")
        inc = Forcing("one-percent",280,clock.date(0))
        self.assertAlmostEqual(inc(clock.date(70*360*86400)),280*1.01**70)
        self.assertEqual(Forcing("abrupt4x",280,clock.date(0))(clock.date(0)),1120)
        with tempfile.TemporaryDirectory() as d, redirect_stdout(StringIO()):
            d=Path(d)
            series=d/"co2.csv"
            series.write_text("year,co2_ppm\n1999,300\n2000,310\n")
            def command(*args):
                main(["run", *map(str,args)])
            common=["--case","historical","--start","1999-12-31T12:00:00",
                    "--truncation",3,"--levels",3,"--dt",1800,"--forcing",series]
            command(*common,"--days",1,"--out",d/"all")
            command(*common,"--days",.5,"--out",d/"one")
            series.unlink()
            command("--restart",d/"one/restart.npz","--days",.5,"--out",d/"two")
            _, full = ClimateModel.load(d/"all/restart.npz")
            _, resumed = ClimateModel.load(d/"two/restart.npz")
            self.compare_states(full,resumed)
            self.assertEqual(resumed.experiment["name"],"historical")

    def test_new_forcing_origin_at_branch(self):
        import json
        with tempfile.TemporaryDirectory() as d, redirect_stdout(StringIO()):
            d = Path(d)
            model = ClimateModel(3, 3, 1800, calendar="360_day")
            initial = model.initial()
            # Date of an existing control checkpoint, many years past its origin.
            initial.steps = 20*360*48
            initial.experiment = {"name":"control", "origin_step":0}
            model.save(d/"control.npz", initial)
            main(["run","--case","one-percent","--restart",str(d/"control.npz"),
                  "--days",".5","--out",str(d/"branch")])
            summary = json.loads((d/"branch/summary.json").read_text())
            self.assertLess(summary["last_interval"]["co2_ppm"],280.01)
            _, state = ClimateModel.load(d/"branch/restart.npz")
            self.assertEqual(state.experiment["origin_step"],initial.steps)

    def test_atmosphere_and_surface_use_same_water_flux(self):
        for scheme in ("split", "leapfrog"):
            model = ClimateModel(3,3,900,scheme=scheme)
            state = model.initial()
            q0 = model.core.diagnostics(state.atmosphere)["mean_water_column_kg_m2"]
            net = 0.0
            for _ in range(96):
                state, diag = model.advance(state)
                net += model.dt/86400*(diag["evaporation_mm_day"]-diag["precipitation_mm_day"])
            q1 = model.core.diagnostics(state.atmosphere)["mean_water_column_kg_m2"]
            self.assertAlmostEqual(q1-q0,net,places=10)

