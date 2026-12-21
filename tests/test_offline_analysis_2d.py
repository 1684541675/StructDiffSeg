import unittest
import numpy as np
from offline_analysis_2d import (boundary_gradient,low_gradient_ids,
    high_error_reliability,failure_groups,extent,measurement)


class TestOfflineAnalysis(unittest.TestCase):
    def test_extent(self):
        a=np.zeros((10,10),dtype=np.uint8)
        a[1:4,2:7]=1
        n,d=extent(a)
        self.assertEqual(n,15)
        self.assertAlmostEqual(d,np.sqrt(20))
        a[:]=0
        a[1,1]=a[4,5]=1
        self.assertEqual(extent(a),(2,5.))
        self.assertEqual(extent(a*0),(0,0.))
        self.assertEqual(measurement(a*0,a)["area_relative_error_pct"],100)
        self.assertEqual(measurement(a*0,a)["diameter_relative_error_pct"],100)
        self.assertIsNone(measurement(a,a*0)["diameter_relative_error_pct"])

    def test_boundary_proxy(self):
        a=np.zeros((8,8,3)); band=np.ones((8,8),dtype=bool)
        self.assertEqual(boundary_gradient(a,band),0)
        a[:,4:]=1
        self.assertGreater(boundary_gradient(a,band),0)
        self.assertIsNone(boundary_gradient(a,band*0))
        rows=[{"case_name":str(i),"boundary_gradient":v} for i,v in enumerate([.3,.1,.2])]
        self.assertEqual(low_gradient_ids(rows),{"1"})

    def test_failure_candidates(self):
        rows=[{"case_name":str(i),"ours_dice":d,"boundary_sdf_mae":e,"high_error_r":r}
              for i,(d,e,r) in enumerate([(.1,.9,.9),(.2,.8,.1),(.9,.1,.5),(.8,.2,.5),(.7,.3,.5),(.6,.4,.5)])]
        groups,_=failure_groups(rows)
        self.assertEqual(groups,{"0":"high_error_high_r","1":"high_error_low_r"})
        e=np.arange(10.).reshape(2,5)
        self.assertAlmostEqual(high_error_reliability(e,1-e/10,np.ones_like(e,dtype=bool)),.15)


if __name__=="__main__":
    unittest.main()
