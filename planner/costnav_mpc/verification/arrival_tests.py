"""Keep speed-tolerance ablation separate from position and final-stop rules."""
import unittest
import numpy as np
from planner.costnav_mpc.configs.defaults import Config
from planner.costnav_mpc.control.mpc import State
from planner.costnav_mpc.evaluation.rollout import arrival_ready


class ArrivalTests(unittest.TestCase):
    def setUp(self):
        self.cfg=Config(position_tolerance=.15); self.goal=np.array([1.,0.,.45])
        self.state=State(np.array([.90,0.,.45]),np.array([.04,0.]),np.zeros(2))

    def test_slight_motion_accepted_only_for_soft_intermediate_goal(self):
        self.assertTrue(arrival_ready(self.state,self.goal,'goal_braking',self.cfg,.05))
        self.assertFalse(arrival_ready(self.state,self.goal,'goal_braking',self.cfg,0.))
        self.assertFalse(arrival_ready(self.state,self.goal,'goal_braking',self.cfg,.05,final=True))

    def test_position_gate_remains_required(self):
        self.state.position[0]=.8; self.state.velocity[:]=0.
        self.assertFalse(arrival_ready(self.state,self.goal,'hold',self.cfg,.05))

    def test_velocity_limit_and_yaw_gate_remain_required(self):
        self.state.velocity[0]=.051
        self.assertFalse(arrival_ready(self.state,self.goal,'goal_braking',self.cfg,.05))
        self.state.velocity[0]=.04; self.state.yaw_rate=.01
        self.assertFalse(arrival_ready(self.state,self.goal,'goal_braking',self.cfg,.05))

    def test_exact_final_stop_is_accepted(self):
        self.state.velocity[:]=0.
        self.assertTrue(arrival_ready(self.state,self.goal,'hold',self.cfg,.05,final=True))


if __name__=='__main__': unittest.main()
