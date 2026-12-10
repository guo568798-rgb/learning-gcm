import csv,gzip,unittest,itertools
import numpy as np
from annual import bounds,OUT,DATA,read
class AnnualChecks(unittest.TestCase):
    def test_bounds_by_enumeration(self):
        v=[4,9,7,3,-2]
        for n in range(1,6):
            x=[np.mean(c) for c in itertools.combinations(v,n)]
            self.assertEqual(bounds(v,n),(min(x),max(x)))
    def test_season_denominators(self):
        rows=read(OUT/'paired_year_summary.csv')
        for y,ns in [(2020,[257,175,113,66,34]),(2021,[391,303,227,162,111])]:
            self.assertEqual([int(r['n']) for r in rows if int(r['year'])==y and r['method']=='combined'],ns)
        self.assertEqual(len(read(OUT/'paired_2020_2021.csv')),1839)
    def test_source_check_and_bounds_eligible_keys(self):
        for r in read(OUT/'official_count_checks.csv'):
            self.assertEqual(r['published_n'],r['matched_official_n'])
        for r in read(OUT/'aggregate_bounds_by_storm.csv'):
            if r['actual_paired_baseline_mean_km']:
                e=float(r['actual_paired_baseline_mean_km'])
                self.assertLessEqual(float(r['smallest_possible_baseline_mean_km'])-.00002,e)
                self.assertGreaterEqual(float(r['largest_possible_baseline_mean_km'])+.00002,e)
    def test_aere_support_recovery(self):
        q=read(OUT/'2022_maximum_comparable_support.csv')
        self.assertEqual([int(r['support_n']) for r in q],[268,193,129,81,53])
        self.assertTrue(all(float(r['gain_lower_km'])>0 and float(r['gain_upper_km'])>=float(r['gain_lower_km']) for r in q))
    def test_annual_calendar_cutoff(self):
        for r in read(OUT/'fit_cutoffs.csv'):self.assertLess(r['last_train_valid_utc'],r['year'])
    def test_independent_old_reproduction(self):
        rows={(r['year'],r['storm_id'],r['issue_utc'],r['lead_h']):r['combined_km'] for r in read(OUT/'eligible_issues.csv') if int(r['lead_h'])<=72 and r['combined_km']}
        p=DATA/'previous_eligible_comparison.csv.gz';same=cross=0
        with gzip.open(p,'rt') as f:
            for r in csv.DictReader(f):
                y=r['target_year'];k=(y,r['storm_id'],r['issue_utc'],r['lead_h']);x=abs(float(rows[k])-float(r['previous_combined_km']))
                if y==r['previous_first_fix_year']:
                    self.assertLessEqual(x,0.000011);same+=1
                else:
                    self.assertEqual((y,r['storm_id'],r['previous_first_fix_year']),('2019','1901','2018'));cross+=1
        self.assertEqual((same,cross),(3093,18))
    def test_annual_interval_usage(self):
        s=read(OUT/'year_contrast.csv');self.assertEqual(len(s),5)
        for r in s:
            self.assertLess(float(r['change_pp_bootstrap_lo']),0);self.assertGreater(float(r['change_pp_bootstrap_hi']),0)
        self.assertEqual(len(read(OUT/'aggregate_bounds_by_year.csv')),20)
        self.assertEqual(sum(int(r['all_published_cases']) for r in read(OUT/'2019_spot_check_results.csv')),42)
if __name__=='__main__':unittest.main(verbosity=2)
