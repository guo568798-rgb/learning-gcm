"""Integrity of the small experiment records distributed with the source checkout."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import unittest

import numpy as np


DOCS = Path(__file__).resolve().parents[1]/"docs"


class ArchivedResultsTests(unittest.TestCase):
    def test_long_runs_match_checksums_and_calendar(self):
        for base in (DOCS/"results", DOCS/"results/t1"):
            manifest = json.loads((base/"long-run-summary.json").read_text(encoding="utf-8"))
            for name, digest in manifest["checksums_sha256"].items():
                self.assertEqual(sha256((base/name).read_bytes()).hexdigest(), digest, msg=str(base/name))
            for case, meta in manifest["configurations"].items():
                with (base/(case+".csv")).open(encoding="utf-8", newline="") as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual([int(row["year"]) for row in rows],
                                 list(range(meta["start"],meta["start"]+meta["years"])))
                self.assertEqual(sum(int(row["steps"]) for row in rows),
                                 round((np.datetime64(f"{meta['start']+meta['years']}-01-01")
                                        - np.datetime64(f"{meta['start']}-01-01")).astype(int)
                                       * 86400/meta["parameters"]["dt"]))

    def test_six_forecasts_share_verified_leads_and_persistence(self):
        for case in ("winter2020","summer2020","typhoon2020"):
            def load(prefix):
                path = DOCS/"experiments"/(prefix+"-"+case+".json")
                return json.loads(path.read_text(encoding="utf-8"))
            direct, nudged = load("forecast"), load("forecast-nudged")
            for result in (direct, nudged):
                self.assertEqual(result["verification_mask"],"intersection_of_direct_nudged_and_analyses")
                self.assertEqual(result["parameters"]["truncation"],21)
                self.assertEqual(result["parameters"]["levels"],8)
                self.assertEqual([row["lead_hours"] for row in result["daily_verification"]],list(range(0,241,24)))
            for d, n in zip(direct["daily_verification"], nudged["daily_verification"]):
                self.assertEqual(d["valid_utc"],n["valid_utc"])
                metrics = [k for k,v in d.items() if isinstance(v, dict) and "model_rmse" in v]
                self.assertGreaterEqual(len(metrics),8)
                for metric in metrics:
                    for key in ("grid_cells","fraction_of_globe","persistence_rmse"):
                        self.assertEqual(d[metric][key],n[metric][key])
                    self.assertGreater(d[metric]["fraction_of_globe"],0)
                    self.assertLessEqual(d[metric]["fraction_of_globe"],1.0000001)
                    for run in (d,n):
                        self.assertTrue(np.isfinite(run[metric]["model_rmse"]))
                        self.assertGreaterEqual(run[metric]["model_rmse"],0)
                    if d["lead_hours"] == 0:
                        self.assertAlmostEqual(d[metric]["persistence_rmse"],0)
