"""One-time handoff from the initial blind region to observed GVF support."""

from dataclasses import dataclass, replace
import math
from typing import NamedTuple

import numpy as np

from common.planning.start_access import (
    StartAccessConfig,
    StartAccessState,
    connector_coordinates,
    resolve_start_access,
)

from ..plan_env.cost_field.goal_value import select_goal_field
from ..traj_utils.support_motion import match_body
from .start_drive import connector_twist, drive_heading
from .support_handoff import has_support

CONFIG = StartAccessConfig(radius_m=2.0, attachment_tolerance_m=0.12, anchor_match_m=0.06)
RADIUS_M = CONFIG.radius_m
WIDTH_M = 0.08
HEIGHT_M = CONFIG.height_tolerance_m
SAMPLE_M = 0.025
_STOP = (0.0, 0.0, 0.0)


def sample_segment(start, end):
    """按固定间距采样起点到接入锚点的线段。"""
    steps = max(1, int(np.ceil(np.linalg.norm(end - start) / SAMPLE_M)))
    return np.linspace(start, end, steps + 1)


@dataclass(frozen=True)
class StartAccess:
    """起点盲区接入段的几何、宽度与代价描述。"""

    origin: np.ndarray
    anchor: np.ndarray
    segment_start: np.ndarray

    def contains(self, points):
        """判断点是否位于接入走廊内。"""
        _, lateral = connector_coordinates(
            points[:, :2], self.segment_start[:2], self.anchor[:2], WIDTH_M, RADIUS_M,
            bounds_origin=self.origin[:2],
        )
        return (
            (np.linalg.norm(points - self.origin, axis=1) <= RADIUS_M + 1e-7)
            & (abs(points[:, 2] - self.origin[2]) <= HEIGHT_M + 1e-7)
            & lateral
        )

    def allows(self, graph, points, body_height, *, committed=False):
        """Check the connector against current geometry and its admission rules.

        A committed connector keeps the initial cost approval. Newly observed
        geometry can still veto motion, and handoff always checks current cost.
        """
        points = np.asarray(points, dtype=float)
        if not len(points) or not np.isfinite(points).all():
            return False
        _, remaining = connector_coordinates(
            points[:, :2], points[0, :2], self.anchor[:2], WIDTH_M, RADIUS_M, bounds_origin=self.origin[:2]
        )
        if (
            np.linalg.norm(points[-1] - self.anchor) > WIDTH_M
            or not self.contains(points).all()
            or not remaining.all()
        ):
            return False
        support = points - [0.0, 0.0, body_height]
        base = graph.tomo.origin - graph.tomo.resolution / 2
        cells = np.floor((support[:, :2] - base) / graph.tomo.resolution).astype(int)
        if ((cells < 0) | (cells >= graph.ids.shape[1:])).any():
            return False
        ix, iy = cells.T
        heights = graph.tomo.ground[:, ix, iy].T - support[:, 2, None]
        same_height = abs(heights) <= 0.075
        obstacle = ((heights > 0.075) & (heights <= body_height + 0.08)).any(axis=1)
        drop = ((heights < -0.075) & (heights >= -body_height)).any(axis=1)
        if obstacle.any():
            return False
        if committed:
            compatible = same_height.any(axis=1)
            return bool(compatible[-1] and not (drop & ~compatible).any())
        observed = (same_height & (graph.ids[:, ix, iy].T >= 0)).any(axis=1)
        if not observed[-1]:
            return False
        first_support = int(observed.argmax())
        # The stance corridor can include coplanar returns scored high at the
        # observation boundary. Geometry and the occupancy sweep still gate it.
        if drop[:first_support].any():
            return False
        tail = points[first_support:]
        return has_support(graph, tail, body_height)


def can_attach(graph, body, goal, body_height, *, targets=None, start_node=None, stationary=False):
    """Check that the first edge of a usable goal field can be entered."""
    if start_node is None:
        start_node = match_body(graph, body, body_height)
    if start_node < 0:
        return False

    def can_follow(field):
        """判断目标场是否支持沿接入段继续前进。"""
        target = graph.xyz[field.successor[start_node]] + [0.0, 0.0, body_height]
        return has_support(graph, sample_segment(body, target), body_height)

    field, _, failure = select_goal_field(
        graph,
        (goal,) if targets is None else targets,
        body_height=body_height,
        start_node=start_node,
        accept=can_follow,
    )
    # A supported robot can wait for new observations without a blind drive.
    return field is not None or (stationary and failure == "no_goal_progress")


def find_start_access(graph, body, goal, body_height, state, map_version=None, *, targets=None):
    """Resolve a straight connector from odom to the nearest viable low-cost support."""
    config = replace(CONFIG, cost_limit=graph.tomo.field.start_access_cost_limit)
    xyz = graph.xyz + [0.0, 0.0, body_height]
    origin = body if state.origin is None else state.origin
    distance = np.linalg.norm(xyz - body, axis=1)
    keep = (
        (np.linalg.norm(xyz - origin, axis=1) <= RADIUS_M + 1e-7)
        & (abs(xyz[:, 2] - origin[2]) <= HEIGHT_M + 1e-7)
        & (np.linalg.norm(xyz[:, :2] - body[:2], axis=1) > 1e-7)
        & (graph.cost >= 0.0)
        & (graph.cost < config.cost_limit)
        & (graph.neighbors >= 0).any(axis=1)
    )
    nodes = np.flatnonzero(keep)
    order = nodes[np.argsort(graph.cost[nodes], kind="stable")]
    _, first = np.unique(xyz[order], axis=0, return_index=True)
    nodes = order[first]
    order = nodes[np.lexsort((nodes, graph.cost[nodes], distance[nodes]))]
    if state.anchor is not None:
        near_anchor = np.linalg.norm(xyz[order] - state.anchor, axis=1) <= CONFIG.anchor_match_m + 1e-7
        order = np.r_[order[near_anchor], order[~near_anchor]]

    selected = -1
    for node in order:
        anchor = xyz[node]
        connector = StartAccess(origin, anchor, body)
        if connector.allows(graph, sample_segment(body, anchor), body_height) and can_attach(
            graph, anchor, goal, body_height, targets=targets
        ):
            selected = node
            break
    return resolve_start_access(
        state, body, xyz[nodes], graph.cost[nodes], nodes == selected, config=config, map_version=map_version
    )


class AccessStep(NamedTuple):
    """一步起点接入执行结果：命令、阶段与是否完成。"""

    command: tuple[float, float, float] | None
    phase: str | None
    refresh_hold: bool = False


class StartAccessExecution:
    """Drive an approved connector and hand off after odom confirms the stop."""

    def __init__(self, pool, clearance_client, frame, body_height, motion, command_period):
        self.pool = pool
        self.clearance_client = clearance_client
        self.frame = frame
        self.body_height = body_height
        self.motion = motion
        self.command_period = command_period
        self.state = StartAccessState()
        self.pending = self.last_attempt = None
        self.connector = self.driving = self.candidate = None
        self.approval = self.check = None
        self.committed = self.blocked = False
        self.brake_stamp = None

    @property
    def active(self):
        """当前是否处于接入驱动或制动状态。"""
        return self.driving is not None or self.brake_stamp is not None

    def diagnostics(self):
        """导出接入段与执行状态诊断。"""
        origin, connector = self.state.origin, self.connector
        return {
            "active": self.active,
            "completed": self.state.completed,
            "radius_m": RADIUS_M,
            "speed_mode": "remaining_distance",
            "max_speed_mps": float(self.motion.max_velocity[0]),
            "origin": None if origin is None else origin.tolist(),
            "anchor": None if connector is None else connector.anchor.tolist(),
        }

    def new_goal(self):
        """新目标到达时复位接入阻塞/完成标志。"""
        self.blocked = False
        self.last_attempt = None

    def reset_drive(self, brake_stamp=None):
        """Drop the current drive, retaining the one-time connector history."""
        self.driving = self.approval = self.candidate = None
        self.committed = False
        if self.check is not None:
            self.clearance_client.remove_pending_request(self.check[0])
            self.check = None
        self.brake_stamp = brake_stamp

    def take_completed(self):
        """取出已完成的接入请求结果。"""
        if self.pending is None or not self.pending[0].done():
            return None
        request, self.pending = self.pending, None
        return request

    def receive(self, request, current_generation):
        """接收新的接入规划请求并校验 generation。"""
        future, generation, state, body = request
        if generation != current_generation or self.state.completed:
            return None
        result = future.result()
        self.state = state
        if not result.active:
            self.candidate = None
            return "no_start_access_anchor"
        self.connector = StartAccess(result.origin, result.anchor, body)
        self.candidate = body, self.connector
        return "start_access_ready"

    def step(self, snapshot, odom, goal, targets, generation, now):
        """Return None when MPPI owns control, otherwise this tick's access output."""
        if self.state.completed:
            return None
        graph, stamp = snapshot.graph, snapshot.stamp
        body = odom.body
        within_connector = self.connector is None or self.connector.contains(body[None])[0]
        start_node = match_body(graph, body, self.body_height)
        attached = within_connector and can_attach(
            graph, body, goal, self.body_height, targets=targets, start_node=start_node, stationary=True
        )
        if self.state.origin is None:
            self._resolve_attachment(body, stamp, attached)
        if self.state.completed:
            return None
        if self.brake_stamp is not None:
            return self._settle(odom, attached, stamp)
        if attached:
            self.reset_drive(brake_stamp=odom.stamp)
            return AccessStep(_STOP, "start_access_braking", True)
        if self.driving is not None:
            return self._drive(graph, odom, now)
        if self._activate_candidate(graph, body):
            return AccessStep(None, "waiting_start_access_clearance", True)
        attempt = generation, stamp
        if self.blocked or self.pending is not None or self.last_attempt == attempt:
            return AccessStep(_STOP, None)
        self.last_attempt = attempt
        state = replace(self.state)
        future = self.pool.submit(
            find_start_access,
            graph,
            body,
            goal,
            self.body_height,
            state,
            map_version=stamp,
            targets=targets,
        )
        self.pending = future, generation, state, body.copy()
        return AccessStep(_STOP, "searching_start_access")

    def _resolve_attachment(self, body, stamp, attached):
        resolve_start_access(
            self.state, body, [], [], [], config=CONFIG, map_version=stamp, attached=attached
        )

    def _settle(self, odom, attached, stamp):
        # Confirm the stop with odom stamped after the brake command.
        vx, vy, wz = odom.twist
        if odom.stamp <= self.brake_stamp or math.hypot(vx, vy) > 0.035 or abs(wz) > 0.12:
            return AccessStep(_STOP, None)
        if attached:
            self._resolve_attachment(odom.body, stamp, True)
        else:
            # Reopen the search only after braking, within the original blind region.
            self.state.anchor = self.connector = None
            self.blocked = False
        self.reset_drive()
        self.last_attempt = None
        phase = "start_access_attached" if attached else "start_access_attachment_lost"
        return AccessStep(_STOP, phase, True)

    def _activate_candidate(self, graph, body):
        candidate, self.candidate = self.candidate, None
        if candidate is None:
            return False
        start, connector = candidate
        if np.linalg.norm(start - body) > 0.12:
            return False
        trace = sample_segment(body, connector.anchor)
        if not connector.allows(graph, trace, self.body_height):
            return False
        self.driving = connector
        return True

    def _drive(self, graph, odom, now):
        connector = self.driving
        body = odom.body
        remaining = connector.anchor[:2] - body[:2]
        axis = connector.anchor[:2] - connector.segment_start[:2]
        trace = sample_segment(body, connector.anchor)
        if remaining @ axis <= 1e-9 or not connector.allows(
            graph, trace, self.body_height, committed=self.committed
        ):
            phase = "start_access_connector_lost" if self.committed else "start_access_stopped"
            self.reset_drive(brake_stamp=odom.stamp if self.committed else None)
            return AccessStep(_STOP, phase, True)
        if not self._cleared(connector, odom, now):
            return AccessStep(_STOP, "waiting_start_access_clearance")
        command = connector_twist(
            body,
            connector.anchor,
            odom.yaw,
            max_forward=self.motion.max_velocity[0],
            max_side=self.motion.max_velocity[1],
            period=self.command_period,
        )
        translating = any(command[:2])
        if translating:
            self.committed = self.blocked = True
        return AccessStep(command, "following_start_access" if translating else "aligning_start_access")

    def _cleared(self, connector, odom, now):
        # Approval applies to the queried pose and expires as the robot moves.
        if self.check is not None:
            future, sent, start = self.check
            done = future.done()
            if done or now - sent > 0.25:
                result = future.result() if done and future.exception() is None else None
                self.clearance_client.remove_pending_request(future)
                self.check = None
                self.approval = (sent, start) if result is not None and result.plan.poses else None
        if self.check is None and self.clearance_client.service_is_ready():
            self._request_clearance(connector, odom, now)
        if self.approval is None:
            return False
        sent, start = self.approval
        return now - sent <= 0.25 and np.linalg.norm(odom.body - start) <= 0.06

    def _request_clearance(self, connector, odom, now):
        # The connector search is also used by offline tools without ROS.
        from nav_msgs.srv import GetPlan

        request = GetPlan.Request()
        for pose, position in ((request.start, odom.body), (request.goal, connector.anchor)):
            pose.header.frame_id = self.frame
            pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = map(float, position)
            pose.pose.orientation.w = 1.0
        direction = connector.anchor[:2] - odom.body[:2]
        travel = math.atan2(direction[1], direction[0])
        facing = drive_heading(travel, odom.yaw)
        request.goal.pose.orientation.z = math.sin(facing / 2.0)
        request.goal.pose.orientation.w = math.cos(facing / 2.0)
        self.check = self.clearance_client.call_async(request), now, odom.body.copy()
