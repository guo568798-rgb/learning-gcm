import unittest,math
from eady_sounding import bulk,wind,read
class ProfileTests(unittest.TestCase):
    def test_direction_and_turning(self):
        u,v=wind(90,12);self.assertAlmostEqual(u,-12);self.assertAlmostEqual(v,0)
        s=bulk((850,1400,10,0,20),(500,5500,-15,90,20),40)
        self.assertEqual(s['speed_only_day-1'],0.0)
        self.assertAlmostEqual(s['delta_vector_m_s'],math.sqrt(800))
        self.assertGreater(s['vector_day-1'],s['zonal_day-1'])
    def test_equator_and_unstable_layer(self):
        x=(850,1000,20,220,10)
        self.assertEqual(bulk(x,(500,5500,-10,270,20),0)['vector_day-1'],0)
        self.assertIsNone(bulk(x,(500,5500,-60,270,20),40)['vector_day-1'])
    def test_observed_units_and_exact_levels(self):
        for s in ['OUN','BOI']:
            lat,_,lv=read(s);self.assertTrue(34<lat<45)
            self.assertEqual(set(lv),{850,700,500,400})
        self.assertEqual(read('BOI')[2][500][-1],32.4)
if __name__=='__main__':unittest.main()
