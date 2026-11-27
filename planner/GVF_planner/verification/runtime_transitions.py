"""Exercise GVF control transitions with real executor state and synthetic futures."""

from concurrent.futures import Future
from dataclasses import replace
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from ..config.settings import DEFAULT_SETTINGS
from ..plan_manage.gvf_mppi_node import GvfMppiNode
from ..plan_manage.start_access import StartAccessExecution
from ..plan_manage.velocity_execution import STOP_TWIST, VelocityExecution, VelocityRequest


def make_node():
    motion = DEFAULT_SETTINGS.velocity
    node = SimpleNamespace(
        access=StartAccessExecution(None, None, "world", 0.32, motion, 0.05),
        velocity=VelocityExecution(None, None, 0.32, motion, 0.05),
        generation=1,
        phase="waiting_for_plan",
        hold=True,
        velocity_rviz=Mock(),
        clear_trajectory=Mock(),
        publish_hold=Mock(),
        publish_velocity=Mock(),
        get_logger=Mock(),
    )

    def status(phase):
        node.phase = phase

    node.status = status
    for name in (
        "stop_navigation", "stop_for_stale_observations", "run_start_access", "run_velocity", "publish_tracking"
    ):
        setattr(node, name, MethodType(getattr(GvfMppiNode, name), node))
    return node


class RuntimeTransitionTests(unittest.TestCase):
    def test_rviz_receives_monotonic_time_and_separate_ros_stamps(self):
        node = make_node()
        node.hold = False
        node.global_route = None
        node.get_clock = Mock()
        ros_stamp = node.get_clock.return_value.now.return_value.to_msg.return_value
        plan_map = SimpleNamespace(stamp=19_000_000_000, graph=object())
        node.velocity.active = SimpleNamespace(snapshot=plan_map, history=SimpleNamespace(plan=object()))
        node.velocity.select_command = Mock(return_value=(STOP_TWIST, None, "mppi_tracking", False))
        node.velocity.schedule = Mock()
        odom = SimpleNamespace(body=np.zeros(3), yaw=0.1, twist=(0.0, 0.0, 0.2))

        node.run_velocity(None, plan_map, odom, (), now=10.0, sim=20.0)

        marker_args = node.velocity_rviz.publish.call_args.kwargs
        self.assertEqual(marker_args["now"], 10.0)
        self.assertIs(marker_args["stamp"], ros_stamp)
        self.assertEqual(marker_args["cost_stamp"], plan_map.stamp)
        self.assertEqual(node.velocity.schedule.call_args.kwargs["sim"], 20.0)

    def test_late_velocity_result_is_discarded_after_observation_reset(self):
        node = make_node()
        future = Future()
        old_map = SimpleNamespace(stamp=1)
        new_map = SimpleNamespace(stamp=2)
        node.velocity.pending = VelocityRequest(future, node.generation, 10.0, 20.0, 0.0, old_map)

        node.stop_navigation("invalid_cost_cloud")
        self.assertIsNone(node.velocity.take_completed())
        future.set_result(("mppi_velocity_ready", object()))
        node.velocity.receive(node.velocity.take_completed(), new_map, node.generation, 10.1, 20.1)
        self.assertIsNone(node.velocity.candidate)

    def test_late_start_access_result_is_discarded_after_observation_reset(self):
        node = make_node()
        future = Future()
        body = np.array([0.0, 0.0, 0.32])
        node.access.pending = future, node.generation, replace(node.access.state), body

        node.stop_navigation("invalid_cost_cloud")
        self.assertIsNone(node.access.take_completed())
        future.set_result(SimpleNamespace(active=True, origin=body, anchor=body + [0.2, 0.0, 0.0]))
        phase = node.access.receive(node.access.take_completed(), node.generation)
        self.assertIsNone(phase)
        self.assertIsNone(node.access.candidate)

    def test_missing_first_observations_reports_waiting_once(self):
        node = make_node()
        node.stop_for_stale_observations()
        self.assertEqual(node.phase, "waiting_for_fresh_cost_and_odom")
        generation = node.generation
        node.stop_for_stale_observations()
        self.assertEqual(node.generation, generation)
        node.publish_velocity.assert_called_with(STOP_TWIST)

    def test_access_exception_ends_the_tick(self):
        node = make_node()
        future = Future()
        future.set_exception(RuntimeError("access solve failed"))
        request = future, node.generation, node.access.state, None
        node.goal = None
        node.access.step = Mock(return_value=None)

        self.assertTrue(node.run_start_access(request, None, None, (), 10.1))
        self.assertEqual(node.phase, "gvf_worker_error")
        node.access.step.assert_not_called()
        node.publish_velocity.assert_called_once_with(STOP_TWIST)

    def test_velocity_exception_ends_the_tick(self):
        node = make_node()
        future = Future()
        future.set_exception(RuntimeError("velocity solve failed"))
        snapshot = SimpleNamespace(stamp=1)
        request = VelocityRequest(future, node.generation, 10.0, 20.0, 0.0, snapshot)
        node.velocity.schedule = Mock()

        node.run_velocity(request, snapshot, None, (), 10.1, 20.1)
        self.assertEqual(node.phase, "mppi_worker_error")
        node.velocity.schedule.assert_not_called()
        node.publish_velocity.assert_called_once_with(STOP_TWIST)


if __name__ == "__main__":
    unittest.main()
