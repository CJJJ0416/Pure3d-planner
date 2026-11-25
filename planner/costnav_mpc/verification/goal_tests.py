"""Endpoint-preserving goal spacing without short terminal micro-segments."""
import unittest
import numpy as np
from planner.costnav_mpc.data.prepare import waypoint_stations


class GoalSpacingTests(unittest.TestCase):
    def test_short_tail_is_redistributed(self):
        stations=waypoint_stations(9.373284,3.)
        self.assertEqual(len(stations),3)
        self.assertEqual(stations[-1],9.373284)
        gaps=np.diff(np.r_[0.,stations])
        self.assertTrue((gaps>=3.).all())
        self.assertLess(np.ptp(gaps),1e-12)

    def test_exact_multiple_has_no_duplicate_endpoint(self):
        np.testing.assert_allclose(waypoint_stations(9.,3.),[3.,6.,9.])

    def test_short_whole_route_retains_final_goal(self):
        np.testing.assert_allclose(waypoint_stations(2.,3.),[2.])

    def test_invalid_lengths_rejected(self):
        for length,spacing in [(0.,3.),(-1.,3.),(3.,0.),(np.nan,3.)]:
            with self.assertRaises(ValueError): waypoint_stations(length,spacing)


if __name__=='__main__': unittest.main()
