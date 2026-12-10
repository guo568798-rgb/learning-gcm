import csv, json, unittest
from collections import Counter
from xml.etree import ElementTree
import numpy as np
from fit_baselines import DATA,RESULTS,METHODS
from verify import read,unique,LEADS

class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=unique(read(RESULTS/'paired_errors.csv'))
        cls.op=unique(read(DATA/'jma_2020_track_errors.csv'))
        cls.s=read(RESULTS/'paired_summary.csv')
    def test_official_counts_and_means(self):
        expect={24:(257,74),48:(175,119),72:(113,176),96:(66,214),120:(34,267)}
        for lead,(n,k) in expect.items():
            a=[float(r['jma_error_km']) for (_,_,l),r in self.p.items() if l==lead]
            self.assertEqual(len(a),n);self.assertAlmostEqual(np.mean(a),k,delta=.5)
        self.assertEqual(len(self.p),645)
    def test_named_case_and_blanks(self):
        key=('2009','2020-09-01T00:00Z',48)
        self.assertEqual(float(self.p[key]['jma_error_km']),145)
        self.assertAlmostEqual(float(self.p[key]['combined_km']),652.96686)
        self.assertNotIn(key[:2]+(72,),self.op)
        self.assertEqual(int(self.op[('2009','2020-08-30T00:00Z',0)]['jma_error_km']),0)
        self.assertTrue(all(k[2]!=12 for k in self.op))
    def test_table_checks(self):
        rows=read(RESULTS/'table4_1_check.csv')
        self.assertEqual(len(rows),24*5)
        self.assertTrue(all(r['count_matches']==r['mean_within_rounding_bound']=='1' for r in rows))
        self.assertTrue(all(not r['abs_sd_discrepancy_km'] or float(r['abs_sd_discrepancy_km'])<=1.0 for r in rows))
    def test_prior_replication_and_cutoff(self):
        a=json.loads((RESULTS/'hindcast_audit.json').read_text());self.assertEqual(a['reproduced_old_rows'],1007)
        self.assertLessEqual(a['max_abs_error_difference_km'],0.000011)
        for r in read(RESULTS/'training_cutoffs.csv'):
            self.assertLess(r['last_train_valid_utc'],'2020');self.assertGreater(int(r['train_rows']),6000)
    def test_storm_clustering_and_shared_origins(self):
        shared=set.intersection(*[{k[:2] for k in self.p if k[2]==l} for l in LEADS])
        self.assertEqual((len(shared), len({k[0] for k in shared})),(34,7))
        by=[r for r in self.s if r['method']=='combined']
        for r in by:
            n=int(r['n']);self.assertEqual(n,sum(int(r[x]) for x in ('jma_smaller_errors','ties','baseline_smaller_errors')))
            self.assertLess(float(r['mean_gain_storm_boot95_lo_km']),float(r['mean_gain_storm_boot95_hi_km']))
            if r['sample'].startswith('same_'):self.assertEqual(n,34)
    def test_all_validity_and_units(self):
        for r in self.p.values():
            for g in ('initial_best_grade','valid_best_grade'):self.assertIn(r[g],('TS','STS','TY'))
            for col in ['jma_error_km',*(m+'_km' for m in METHODS)]:
                self.assertTrue(0<=float(r[col])<20000)
        flows=read(RESULTS/'coverage.csv')
        for r in flows:self.assertEqual(r['jma_official_scored'],r['paired_rows'])
    def test_real_counterexample(self):
        d=[p for k,p in self.p.items() if k[0]=='2012' and k[2]==48]
        self.assertEqual(len(d),5)
        self.assertTrue(all(float(r['combined_km'])<float(r['jma_error_km']) for r in d))
    def test_stress_scenario_reuse(self):
        s=read(RESULTS/'initial_position_scenarios.csv');self.assertEqual(len(s),10)
        for l,n in zip(LEADS,(252,172,112,66,34)):
            both=[r for r in s if int(r['lead_h'])==l];self.assertEqual(len(both),2)
            self.assertTrue(all(int(r['cases_with_three_known_offsets'])==n for r in both))
            self.assertEqual(both[0]['combined_best_track_mean_km'],both[1]['combined_best_track_mean_km'])
            for r in both:self.assertLess(float(r['simulated_season_mean_p05_km']),float(r['simulated_season_mean_p95_km']))
    def test_figure_outputs(self):
        for f in ['paired_skill.svg','storm_differences.svg']:
            root=ElementTree.parse(RESULTS/f).getroot();self.assertIn('svg',root.tag)
if __name__=='__main__':unittest.main(verbosity=2)
