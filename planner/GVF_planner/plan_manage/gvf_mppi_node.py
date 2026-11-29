"""Connect ROS navigation topics and run the GVF control loop."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from nav_msgs.srv import GetPlan
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Bool, Header, String
from visualization_msgs.msg import Marker

from ..config.settings import CONFIG_PATH, DEFAULT_SETTINGS, load_settings
from ..visualization.rviz_mppi import MppiRviz
from .global_route import GlobalRoute
from .mppi_execution import MppiExecution
from .observations import ObservationBuffer, stamp_ns, xyz
from .risk_worker import RiskWorker
from .start_access import StartAccessExecution
from .support_handoff import reached_goal_support
from .velocity_execution import STOP_TWIST, VelocityExecution

CONTROL_PERIOD_S = 0.05


class GvfMppiNode(Node):
    """GVF+MPPI 的 ROS 节点：接入、速度执行、状态与可视化。"""

    def __init__(self, args):
        super().__init__(
            "gvf_scan_bridge",
            parameter_overrides=[Parameter("use_sim_time", value=args.use_sim_time == "true")],
        )
        config = getattr(args, "settings", DEFAULT_SETTINGS)
        self.frame = args.frame or config.frame
        self.body_height = config.body_height_m if args.body_height is None else args.body_height
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.worker = RiskWorker(args.network_python, args.checkpoint, device=config.risk_device)
        self.observations = ObservationBuffer(
            self.frame, config.odom_child_frame, config.field, self.get_logger()
        )
        clearance_client = self.create_client(GetPlan, "/scan/gvf/check_start_access")
        self.access = StartAccessExecution(
            self.pool, clearance_client, self.frame, self.body_height, config.velocity, CONTROL_PERIOD_S
        )
        solver = MppiExecution(self.worker, self.body_height, config.velocity)
        self.velocity = VelocityExecution(
            self.pool, solver, self.body_height, config.velocity, CONTROL_PERIOD_S
        )

        self.goal = self.global_route = None
        self.generation = self.cancel_stamp = self.global_stamp = 0
        self.global_sample_distance = args.global_sample_distance
        self.last_heartbeat = 0.0
        self.hold = True
        self.phase = "waiting_goal"

        durable = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.velocity_pub = self.create_publisher(Twist, args.cmd_vel_topic or config.cmd_vel_topic, 1)
        self.path_pub = self.create_publisher(Path, "/scan/gvf/mppi_trajectory", durable)
        self.velocity_rviz = MppiRviz(self, self.frame, self.body_height)
        self.hold_pub = self.create_publisher(Bool, "/entry/navigation/hold", durable)
        self.status_pub = self.create_publisher(String, "/scan/gvf/status", durable)
        if args.global_path_topic:
            self.global_path_pub = self.create_publisher(Path, "/scan/gvf/sampled_global_path", durable)
            self.create_subscription(Path, args.global_path_topic, self.on_global_path, durable)
        else:
            self.create_subscription(PoseStamped, config.manual_goal_topic, self.on_goal, 10)
        self.create_subscription(
            Odometry, config.odom_topic, self.observations.on_odom, qos_profile_sensor_data
        )
        self.create_subscription(PointCloud2, config.cost_cloud_topic, self.on_cloud, durable)
        self.create_subscription(Marker, config.cost_box_topic, self.observations.on_box, durable)
        self.create_subscription(Header, "/scan/planning/cancel_goal", self.on_cancel, durable)
        self.timer = self.create_timer(
            CONTROL_PERIOD_S, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME)
        )
        self.publish_hold(True)
        self.status("waiting_goal")

    def tick(self):
        """Commit observations, give start access priority, then run MPPI."""
        self.observations.update_snapshot()
        now = time.monotonic()
        sim_ns = self.get_clock().now().nanoseconds
        if now - self.last_heartbeat >= 0.25:
            self.publish_hold(self.hold)
        # Release completed worker slots even when this tick cannot use the result.
        start_request = self.access.take_completed()
        velocity_request = self.velocity.take_completed()
        if self.goal is None:
            return
        if not self.observations.fresh(now=now, sim_ns=sim_ns):
            self.stop_for_stale_observations()
            return
        if self.count_publishers(self.velocity_pub.topic_name) != 1:
            if self.phase != "mppi_command_topic_busy":
                self.stop_navigation("mppi_command_topic_busy")
            return

        snapshot, odom = self.observations.snapshot, self.observations.odom
        targets = self.navigation_targets(odom.body, snapshot.bounds)
        route = self.global_route
        if (route is None or route.arc[-1] - route.progress <= 0.25) and reached_goal_support(
            snapshot.graph, odom.body, self.goal, self.body_height
        ):
            self.goal = None
            self.stop_navigation("goal_reached")
            return
        if self.run_start_access(start_request, snapshot, odom, targets, now):
            return

        self.run_velocity(velocity_request, snapshot, odom, targets, now=now, sim=sim_ns * 1e-9)

    def run_start_access(self, request, snapshot, odom, targets, now):
        """执行起点盲区接入阶段并更新执行状态。"""
        if request is not None:
            try:
                phase = self.access.receive(request, self.generation)
            except Exception as error:
                self.get_logger().error(f"GVF planning failed: {error}")
                self.stop_navigation("gvf_worker_error")
                return True
            if phase is not None:
                self.status(phase)
        step = self.access.step(snapshot, odom, self.goal, targets, self.generation, now)
        if step is None:
            return False
        if step.command is not None:
            self.publish_velocity(step.command)
        if step.refresh_hold:
            self.publish_hold(True)
        if step.phase is not None and step.phase != self.phase:
            self.status(step.phase)
        return True

    def run_velocity(self, request, snapshot, odom, targets, now, sim):
        """接收/选择/调度 MPPI 速度规划并发布跟踪结果。"""
        previous = self.velocity.active
        if request is not None:
            try:
                self.velocity.receive(request, snapshot, self.generation, now=now, sim=sim)
            except Exception as error:
                self.get_logger().error(f"GVF velocity planning failed: {error}")
                self.stop_navigation("mppi_worker_error")
                return
        command, warm, phase, is_new = self.velocity.select_command(snapshot, odom, now=now, sim=sim)
        self.velocity.schedule(
            snapshot, odom, targets, self.generation, warm, now=now, sim=sim,
            debug=self.velocity_rviz.requested(),
        )
        self.publish_tracking(odom, command, phase, is_new, had_plan=previous is not None, now=now)

    def publish_tracking(self, odom, command, phase, is_new, *, had_plan, now):
        """发布预测轨迹、速度、hold 心跳和 RViz 状态。"""
        active = self.velocity.active
        if is_new:
            self.path_pub.publish(
                self.path_message(active.history.plan.body_xyz, self.get_clock().now().to_msg())
            )
        if active is None and had_plan:
            self.clear_trajectory()
        self.publish_velocity(command)
        hold = active is None
        if hold != self.hold:
            self.publish_hold(hold)
        if phase != self.phase or is_new:
            self.status(phase)
        if active is None:
            return
        plan_map = active.snapshot
        global_path = None if self.global_route is None else self.global_route.points
        self.velocity_rviz.publish(
            now=now,
            stamp=self.get_clock().now().to_msg(),
            cost_stamp=plan_map.stamp,
            graph=plan_map.graph,
            plan=active.history.plan,
            body=odom.body,
            yaw=odom.yaw,
            yaw_rate=odom.twist[2],
            command=command,
            global_path=global_path,
        )

    def publish_hold(self, hold):
        """发布 hold 心跳并记录时间。"""
        self.hold = hold
        self.last_heartbeat = time.monotonic()
        self.hold_pub.publish(Bool(data=hold))

    def status(self, phase):
        """发布当前阶段、进度和诊断 JSON。"""
        if self.phase != phase:
            self.phase = phase
            self.get_logger().info(phase)
        snapshot = self.observations.snapshot
        status = {
            "phase": phase,
            "hold": self.hold,
            "global_route_progress_m": None if self.global_route is None else self.global_route.progress,
            "cost_stamp": None if snapshot is None else snapshot.stamp,
            "start_access": self.access.diagnostics(),
        }
        guidance = self.velocity.diagnostics()
        if guidance is not None:
            status["guidance"] = guidance
        self.status_pub.publish(String(data=json.dumps(status)))

    def on_cloud(self, message):
        """接收 cost 点云，非法时触发停车。"""
        if self.observations.on_cloud(message):
            self.stop_navigation("invalid_cost_cloud")

    def clear_trajectory(self):
        """清空预测轨迹与 RViz 显示。"""
        self.path_pub.publish(self.path_message([], self.get_clock().now().to_msg()))
        self.velocity_rviz.clear()

    def stop_navigation(self, phase):
        """停车、复位执行状态并发布停止原因。"""
        # A pending solve still occupies the worker, but its result is obsolete.
        self.generation += 1
        self.access.reset_drive(brake_stamp=self.access.brake_stamp)
        if self.velocity.active is not None:
            self.clear_trajectory()
        else:
            self.velocity_rviz.clear()
        self.velocity.reset()
        self.publish_velocity(STOP_TWIST)
        self.publish_hold(True)
        self.status(phase)

    def stop_for_stale_observations(self):
        """观测过期或缺失时保持/进入停车。"""
        waiting = "waiting_for_fresh_cost_and_odom"
        if self.phase not in (waiting, "invalid_cost_cloud"):
            self.stop_navigation(waiting)
            return
        self.publish_velocity(STOP_TWIST)

    def on_goal(self, message):
        """处理人工目标并校验坐标系/有限性/时间戳。"""
        goal = np.asarray(xyz(message.pose.position))
        if message.header.frame_id != self.frame or not np.isfinite(goal).all():
            self.get_logger().warning("GVF requires a finite goal in the planning frame")
            return
        stamp = stamp_ns(message.header.stamp)
        if stamp and stamp <= self.cancel_stamp:
            return
        if self.goal is not None and np.linalg.norm(goal - self.goal) < 0.01:
            return
        self.set_goal(goal, "waiting_for_plan")

    def set_goal(self, goal, phase):
        """设置当前目标与执行阶段。"""
        self.goal = goal
        self.access.new_goal()
        self.stop_navigation(phase)

    def on_global_path(self, message):
        """处理全局路径消息并更新采样路线。"""
        stamp = stamp_ns(message.header.stamp)
        if stamp <= max(self.global_stamp, self.cancel_stamp):
            return
        if message.header.frame_id != self.frame or any(
            p.header.frame_id not in ("", self.frame) for p in message.poses
        ):
            self.get_logger().warning("GVF requires the entire global path in the planning frame")
            return
        if not message.poses:
            self.on_cancel(message.header)
            return
        try:
            route = GlobalRoute.sampled(
                [xyz(p.pose.position) for p in message.poses], self.global_sample_distance
            )
        except ValueError as error:
            self.get_logger().warning(f"Rejected global path: {error}")
            return
        self.global_stamp = stamp
        previous = self.global_route
        if previous is not None and np.array_equal(previous.points, route.points):
            return
        self.global_route = route
        self.global_path_pub.publish(self.path_message(route.points, message.header.stamp))
        self.set_goal(route.points[-1], "global_path_received")

    def on_cancel(self, message):
        """处理 SCAN 取消请求并清空目标。"""
        stamp = stamp_ns(message.stamp)
        if self.global_route is not None and stamp < self.global_stamp:
            return
        self.cancel_stamp = max(self.cancel_stamp, stamp)
        if self.global_route is not None:
            self.global_route = None
            self.global_path_pub.publish(self.path_message([], message.stamp))
        self.goal = None
        self.stop_navigation("cancelled")

    def navigation_targets(self, body, bounds):
        """返回当前全局路线和人工目标对应的导航目标集合。"""
        if self.global_route is None:
            return (self.goal,)
        targets = self.global_route.targets(body, bounds)
        # The endpoint provides a fallback when the nearby path crosses an observation gap.
        if np.array_equal(targets[0], self.goal):
            return targets
        return (*targets, self.goal)

    def path_message(self, points, stamp):
        """把世界坐标点列构造为 ROS Path 消息。"""
        message = Path()
        message.header.frame_id = self.frame
        message.header.stamp = stamp
        for position in points:
            pose = PoseStamped()
            pose.header = message.header
            pose.pose.position.x, pose.pose.position.y = map(float, position[:2])
            pose.pose.position.z = float(position[2])
            pose.pose.orientation.w = 1.0
            message.poses.append(pose)
        return message

    def publish_velocity(self, control):
        """确认唯一 cmd_vel 发布者后发布速度。"""
        if self.count_publishers(self.velocity_pub.topic_name) != 1:
            return
        msg = Twist()
        msg.linear.x, msg.linear.y, msg.angular.z = map(float, control)
        self.velocity_pub.publish(msg)

    def close(self):
        """退出时发布停车、hold 并清理 RViz。"""
        if rclpy.ok():
            self.publish_velocity(STOP_TWIST)
            self.publish_hold(True)
            self.velocity_rviz.clear()
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.worker.close()


def main():
    """命令行入口：解析参数并启动 GVF+MPPI 节点。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network-python", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--use-sim-time", choices=["true", "false"], required=True)
    parser.add_argument("--config", default=str(CONFIG_PATH), help="GVF planner YAML")
    parser.add_argument("--frame")
    parser.add_argument("--body-height", type=float)
    # The existing Entry launch still supplies the historical SCAN spline offset.
    parser.add_argument("--scan-body-height", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--global-path-topic")
    parser.add_argument("--global-sample-distance", type=float, default=0.40)
    parser.add_argument(
        "--cmd-vel-topic",
        nargs="?",
        const="",
        help="Use MPPI velocity output, optionally overriding YAML cmd_vel",
    )
    args = parser.parse_args()
    if args.cmd_vel_topic is None:
        parser.error("GVF requires direct velocity output. Use the gvf_mppi backend or pass --cmd-vel-topic.")
    try:
        args.settings = load_settings(args.config)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(f"Invalid GVF configuration {args.config}: {error}")
    if args.body_height is None:
        args.body_height = args.settings.body_height_m
    if not np.isfinite(args.body_height) or args.body_height <= 0.0:
        parser.error("Expected finite positive GVF body height")
    if not np.isfinite(args.global_sample_distance) or args.global_sample_distance <= 0.0:
        parser.error("Expected positive finite global path sample distance")
    rclpy.init()
    node = GvfMppiNode(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
