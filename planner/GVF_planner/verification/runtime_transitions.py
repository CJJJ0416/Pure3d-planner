"""Exercise GVF control transitions with real executor state and synthetic futures."""

from concurrent.futures import Future
from dataclasses import replace
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from ..config.settings import DEFAULT_SETTINGS
from ..plan_manage.gvf_mppi_node import GvfMppiNode
from ..plan_env.cost_field.tomogram import SupportGraph, Tomogram
from ..plan_manage.start_access import StartAccess, StartAccessExecution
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

    def test_lost_start_access_brakes_reselects_and_checks_clearance_before_handoff(self):
        node = make_node()
        access = node.access
        origin, old_anchor = np.array([0., .2, .32]), np.array([.8, .2, .32])
        access.state.origin, access.state.anchor = origin.copy(), old_anchor.copy()
        access.connector = access.driving = StartAccess(origin, old_anchor, origin)
        access.committed = access.blocked = True
        access.approval = (0., old_anchor)
        clearance = Future()
        access.clearance_client = Mock()
        access.clearance_client.call_async.return_value = clearance

        def submit(function, *args, **kwargs):
            future = Future()
            future.set_result(function(*args, **kwargs))
            return future

        access.pool = Mock()
        access.pool.submit.side_effect = submit
        ground = np.full((1, 22, 7), np.nan)
        ground[:, 9:21, 1:6] = 0.
        graph = SupportGraph(Tomogram(np.where(np.isfinite(ground), .1, np.nan), ground, np.zeros(2), .1, True))
        snapshot = SimpleNamespace(graph=graph, bounds=np.array([[-.05, -.05, -2.], [2.15, .65, 3.]]), stamp=10)
        goal = np.array([1.8, .2, .32])
        odom = SimpleNamespace(body=np.array([.82, .2, .32]), stamp=20, twist=(.2, 0., 0.), yaw=0.)

        def tick(now):
            return access.step(snapshot, odom, goal, (goal,), node.generation, now)

        self.assertEqual(tick(.0).phase, "start_access_connector_lost")
        node.stop_navigation("waiting_for_fresh_cost_and_odom")
        self.assertEqual(access.brake_stamp, 20)
        odom.stamp += 1
        self.assertEqual(tick(.05).command, STOP_TWIST)
        access.pool.submit.assert_not_called()
        np.testing.assert_array_equal(access.state.anchor, old_anchor)
        odom.stamp += 1
        odom.twist = STOP_TWIST
        self.assertEqual(tick(.1).phase, "start_access_attachment_lost")
        np.testing.assert_array_equal(access.state.origin, origin)
        self.assertIsNone(access.state.anchor)
        self.assertIsNone(access.approval)

        self.assertEqual(tick(.15).phase, "searching_start_access")
        self.assertEqual(access.receive(access.take_completed(), node.generation), "start_access_ready")
        np.testing.assert_array_equal(access.connector.segment_start, odom.body)
        self.assertGreater(access.connector.anchor[0], odom.body[0])
        self.assertEqual(tick(.2).phase, "waiting_start_access_clearance")
        self.assertEqual(tick(.25).command, STOP_TWIST)
        request = access.clearance_client.call_async.call_args.args[0]
        self.assertAlmostEqual(request.start.pose.position.x, odom.body[0])
        self.assertAlmostEqual(request.goal.pose.position.x, access.connector.anchor[0])
        clearance.set_result(SimpleNamespace(plan=SimpleNamespace(poses=[object()])))
        self.assertGreater(tick(.3).command[0], 0.)

        odom.body, odom.twist = access.connector.anchor.copy(), (.1, 0., 0.)
        odom.stamp += 1
        self.assertEqual(tick(.35).phase, "start_access_braking")
        odom.stamp += 1
        odom.twist = STOP_TWIST
        self.assertEqual(tick(.4).phase, "start_access_attached")
        self.assertTrue(access.state.completed)
        self.assertIsNone(tick(.45))

    def test_recovery_corridor_uses_current_position_inside_the_original_radius(self):
        origin, body, anchor = np.array([0., 0., .32]), np.array([1.8, .2, .32]), np.array([1.8, .5, .32])
        connector = StartAccess(origin, anchor, body)
        self.assertTrue(connector.contains(np.array([body, anchor])).all())
        outside = np.array([2.01, .2, .32])
        self.assertFalse(StartAccess(origin, outside, body).contains(outside[None])[0])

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
