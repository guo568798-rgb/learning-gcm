import csv
from pathlib import Path
import unittest
from intervals import empirical,metrics,sequential,diagnose,HERE
import numpy as np

class IntervalVerification(unittest.TestCase):
    def test_interval_score(self):
        self.assertEqual(metrics(0,-1,1,.25)['interval_score'],2.)
        self.assertEqual(metrics(1.5,-1,1,.25)['interval_score'],7.)
        self.assertEqual(metrics(-1.5,-1,1,.25)['interval_score'],7.)
        self.assertEqual(metrics(.5,.5,.5,.7)['covered'],1)
        self.assertAlmostEqual(metrics(.5,.5,.5,.7)['brier'],.09)

    def test_empirical_quantiles_and_probability(self):
        low,hi,p=empirical(1,np.arange(-10,11,dtype=float))
        self.assertEqual((low,hi),(-7,9))
        self.assertAlmostEqual(p,11.5/22)

    def test_future_targets_cannot_change_current_prediction(self):
        with (HERE.parent/'results'/'hindcasts.csv').open(encoding='utf-8',newline='') as f:
            raw=[r for r in csv.DictReader(f) if int(r['lead'])==6 and r['origin']<='2005-01']
        altered=[dict(r) for r in raw]
        for r in altered:
            if r['target']>'2005-01':
                r['actual']='12345'
        ref=sequential(raw,[6],'2005-01')
        alt=sequential(altered,[6],'2005-01')
        self.assertEqual(len(ref),4)
        for a,b in zip(ref,alt):
            for k in ('lower80','upper80','p_warm','point','calibration_n'):
                self.assertEqual(a[k],b[k])
            self.assertLessEqual(a['latest_calibration_target'],a['origin'])
            self.assertNotEqual(a['actual'],b['actual'])

if __name__=='__main__':unittest.main()
