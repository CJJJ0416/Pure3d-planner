"""Collect ROS observations and commit one synchronized support graph per tick."""

import math
import time
from typing import NamedTuple

import numpy as np
from sensor_msgs.msg import PointField
from visualization_msgs.msg import Marker

from ..plan_env.cost_field.tomogram import SupportGraph, Tomogram

COST_CLOUD_FIELDS = tuple(
    (name, index * 4, PointField.FLOAT32, 1) for index, name in enumerate(("x", "y", "z", "trav_cost"))
)


class OdomSample(NamedTuple):
    """一帧 odom 采样：机体位置、速度、yaw 与时间。"""

    body: np.ndarray
    yaw: float
    twist: np.ndarray
    stamp: int
    received_wall: float


class CostSnapshot(NamedTuple):
    """同一时间戳下的 cost 栅格、支撑图与风险图快照。"""

    stamp: int
    received_wall: float
    bounds: np.ndarray
    graph: SupportGraph


def stamp_ns(stamp):
    """把 ROS 时间戳转换为纳秒整数。"""
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def xyz(point):
    """把 ROS Point 转换为 [x, y, z] 列表。"""
    return [point.x, point.y, point.z]


def _remember(queue, stamp, value):
    queue[stamp] = value
    if len(queue) > 4:
        del queue[min(queue)]


class ObservationBuffer:
    """缓存并对齐 odom、cost 点云和感知盒观测。"""

    def __init__(self, frame, odom_child_frame, field, logger):
        self.frame = frame
        self.odom_child_frame = odom_child_frame
        self.field = field
        self.logger = logger
        self.odom = self.snapshot = None
        self.clouds, self.boxes = {}, {}
        self.cost_watermark = 0

    def on_odom(self, message):
        """接收并校验 odom 消息。"""
        if message.header.frame_id != self.frame or message.child_frame_id != self.odom_child_frame:
            self.logger.warning(
                f"GVF odom expects {self.frame}/{self.odom_child_frame}, "
                f"received {message.header.frame_id}/{message.child_frame_id}",
                throttle_duration_sec=5.0,
            )
            return
        pose, twist = message.pose.pose, message.twist.twist
        body = np.asarray(xyz(pose.position))
        q = pose.orientation
        measured = np.array([twist.linear.x, twist.linear.y, twist.angular.z])
        if not np.isfinite([*body, q.x, q.y, q.z, q.w, *measured]).all():
            return
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.odom = OdomSample(body, yaw, measured, stamp_ns(message.header.stamp), time.monotonic())

    def on_cloud(self, message):
        """Return whether the cloud invalidated the map used for navigation."""
        stamp = stamp_ns(message.header.stamp)
        if stamp < self.cost_watermark:
            return False
        fields = tuple((f.name, f.offset, f.datatype, f.count) for f in message.fields)
        if (
            message.width
            and message.header.frame_id == self.frame
            and fields == COST_CLOUD_FIELDS
            and not message.is_bigendian
            and message.height == 1
            and message.point_step == 16
            and len(message.data) == message.width * 16
        ):
            cloud = np.frombuffer(message.data, dtype="<f4").reshape(-1, 4).copy()
            _remember(self.clouds, stamp, cloud)
            return False
        # An older invalidation cannot erase a newer pair queued for this tick.
        if self.odom is not None and stamp < self.latest_paired_stamp():
            return False
        self.clouds.clear()
        self.cost_watermark = stamp
        self.snapshot = None
        return True

    def on_box(self, message):
        """接收并校验感知盒 Marker 消息。"""
        if (
            message.header.frame_id != self.frame
            or message.type != Marker.LINE_LIST
            or len(message.points) != 24
        ):
            return
        points = np.asarray([xyz(p) for p in message.points])
        bounds = np.vstack((points.min(axis=0), points.max(axis=0)))
        if np.allclose(bounds[1] - bounds[0], [6.0, 6.0, 5.0], rtol=0.0, atol=1e-6):
            _remember(self.boxes, stamp_ns(message.header.stamp), bounds)

    def latest_paired_stamp(self):
        """返回 cost 与 box 同时可用的最新时间戳。"""
        return max(self.clouds.keys() & self.boxes.keys(), default=self.cost_watermark)

    def update_snapshot(self):
        """在配对时间戳上构建 CostSnapshot。"""
        stamp = self.latest_paired_stamp()
        if stamp <= self.cost_watermark or self.odom is None:
            return
        bounds = self.boxes[stamp]
        tomo = Tomogram.observed(
            self.clouds[stamp],
            bounds.mean(axis=0),
            bounds=bounds,
            height_origin=self.odom.body[2],
            confirm_surfaces=self.field.confirm_surfaces,
            field=self.field,
        )
        graph = SupportGraph(tomo)
        self.snapshot = CostSnapshot(stamp, time.monotonic(), bounds, graph)
        self.cost_watermark = stamp

    def fresh(self, now, sim_ns):
        """判断当前 odom/cost 观测是否在时效窗口内。"""
        odom, cost = self.odom, self.snapshot
        if odom is None or cost is None:
            return False
        # Wall time also detects a sensor that stopped while simulation time is paused.
        return (
            now - cost.received_wall < 2.0
            and now - odom.received_wall < 0.5
            and -0.1e9 <= sim_ns - odom.stamp < 0.5e9
            and -0.1e9 <= sim_ns - cost.stamp < 1.5e9
        )
