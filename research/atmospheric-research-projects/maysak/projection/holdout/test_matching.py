import csv,itertools,random,unittest
import numpy as np
from score import HERE,lows,matching
class MatchingTests(unittest.TestCase):
    def test_against_bruteforce(self):
        rng=random.Random(212)
        for _ in range(30):
            g=[[j for j in range(4) if rng.random()<.4] for i in range(4)]
            v=max(sum(j in g[i] for i,j in enumerate(p)) for p in itertools.permutations(range(4)))
            self.assertEqual(len(matching(g)),v)
    def test_periodic_dateline(self):
        f=np.full((4,6),10.);f[2,0]=5.;lat=np.array([-60,-20,20,60.])
        self.assertIn((2,0),lows(f,lat));f[2,-1]=5.4;self.assertNotIn((2,0),lows(f,lat))
    def test_case_bookkeeping(self):
        with (HERE/"summary.csv").open() as f:r=list(csv.DictReader(f))
        x=[q for q in r if q['case']=='two_holdouts']
        self.assertTrue(all(int(q['days'])==22 and int(q['n_reference'])==252 for q in x))
        for q in r:
            self.assertLessEqual(int(q['n_exact']),int(q['n_within750']))
            self.assertEqual(int(q['n_within750'])+int(q['n_ref_unmatched']),int(q['n_reference']))
if __name__=="__main__":unittest.main()
