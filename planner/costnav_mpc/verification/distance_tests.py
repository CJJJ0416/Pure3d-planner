"""Tests for path-independent cost-distance supervision."""
import unittest

import numpy as np

from planner.costnav_mpc.data.distance_teacher import CostDistanceTeacher


class CostDistanceTests(unittest.TestCase):
    def plane(self):
        cost=np.zeros((101,101))
        cost[50,50]=1.
        return cost

    def test_point_robot_margin(self):
        teacher=CostDistanceTeacher(self.plane(),[-5.,-5.],.1)
        result=teacher.query([[.5,0.],[0.,0.]])
        expected=.5-.15-np.sqrt(2)*.05
        self.assertAlmostEqual(float(result['distance'][0]),expected,places=6)
        self.assertLess(float(result['distance'][1]),0.)
        np.testing.assert_allclose(result['gradient'][0],[1.,0.],atol=1e-6)

    def test_distance_gradient_matches_query(self):
        teacher=CostDistanceTeacher(self.plane(),[-5.,-5.],.1)
        point=np.array([.42,.31])
        numerical=[]
        for axis in np.eye(2)*1e-3:
            numerical.append((teacher.query([point+axis])['distance'][0]-
                              teacher.query([point-axis])['distance'][0])/.002)
        result=teacher.query([point])
        self.assertTrue(result['gradient_valid'][0])
        np.testing.assert_allclose(result['gradient'][0],numerical,atol=1e-4)

    def test_zero_and_threshold_cost_remain_traversable(self):
        cost=np.zeros((101,101)); cost[50,50]=.3
        teacher=CostDistanceTeacher(cost,[-5.,-5.],.1)
        result=teacher.query([[0.,0.]])
        self.assertIsNone(teacher.tree)
        self.assertGreater(result['distance'][0],4.)

    def test_missing_and_outside_cost_are_high(self):
        cost=self.plane(); cost[40,40]=np.nan
        teacher=CostDistanceTeacher(cost,[-5.,-5.],.1)
        result=teacher.query([[-1.,-1.],[-6.,0.]])
        np.testing.assert_array_equal(result['cost'],[1.,1.])
        self.assertLess(result['distance'][0],0.)
        self.assertFalse(result['gradient_valid'][1])

    def test_translation_does_not_change_label(self):
        a=CostDistanceTeacher(self.plane(),[-5.,-5.],.1)
        b=CostDistanceTeacher(self.plane(),[-8.,-7.],.1)
        first=a.query([[.6,.2]])
        second=b.query([[-2.4,-1.8]])
        np.testing.assert_allclose(first['distance'],second['distance'],atol=1e-6)
        np.testing.assert_allclose(first['gradient'],second['gradient'],atol=1e-6)

    def test_ambiguous_nearest_point_masks_gradient(self):
        cost=np.zeros((101,101)); cost[50,48]=cost[50,52]=1.
        result=CostDistanceTeacher(cost,[-5.,-5.],.1).query([[0.,0.]])
        self.assertFalse(result['gradient_valid'][0])

    def test_inside_high_cost_region_points_toward_low_cost(self):
        cost=np.zeros((101,101)); cost[40:61,40:61]=1.
        result=CostDistanceTeacher(cost,[-5.,-5.],.1).query([[.6,0.]])
        self.assertLess(result['distance'][0],0.)
        np.testing.assert_allclose(result['gradient'][0],[1.,0.],atol=1e-6)


if __name__=='__main__':
    unittest.main()
