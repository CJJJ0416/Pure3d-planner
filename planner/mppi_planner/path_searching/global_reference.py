"""EGO/SCAN global Path input and arc-length local targets. No Torch or ROS import.

The sampling rule is SCANReplanFSM::getLocalTarget's RollingReference branch:
project the measured body XYZ, then at(min(length, projected_arc + horizon)).
The existing common reference helpers preserve corners, endpoint and height.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from common.planning.rolling_reference import remaining_reference, sample_reference
from planner.mppi_planner.traj_utils.coordinates import rotation


@dataclass(frozen=True)
class ReferenceOptions:
    """全局参考模式、话题名、前视距离与到达容差配置。"""

    reference_mode: str = "direct_goal"
    global_path_topic: str = "/pct_path"
    global_lookahead_m: float = 3.0

    def __post_init__(self):
        if self.reference_mode not in ("direct_goal", "global_path"):
            raise ValueError("reference_mode must be direct_goal or global_path")
        if not isinstance(self.global_path_topic, str) or not self.global_path_topic.startswith("/"):
            raise ValueError("global_path_topic must be an absolute ROS topic")
        if self.global_path_topic in ("/pure_path", "/entry/mppi/global_path"):
            raise ValueError("global_path_topic cannot subscribe to an MPPI output path")
        if not np.isfinite(self.global_lookahead_m) or self.global_lookahead_m <= 0:
            raise ValueError("global_lookahead_m must be positive")


def load_options(path):
    """从 YAML 读取并校验全局参考配置。"""
    config = yaml.safe_load(Path(path).read_text()) or {}
    return ReferenceOptions(**config.get("mppi", {}))


class GlobalReference:
    """保存滚动全局路径、版本与最近一次投影结果。"""

    def __init__(self):
        self.points = None
        self.version = 0

    def clear(self):
        """清空当前全局参考并递增版本号。"""
        if self.points is not None:
            self.points = None
            self.version += 1

    def set(self, points, expected_goal=None):
        """重采样并设置新的全局参考路径。"""
        points = sample_reference(points, spacing=0.1)
        if expected_goal is not None and np.linalg.norm(points[-1] - expected_goal) > 0.5:
            raise ValueError("Global path endpoint differs from the current manual goal by more than 0.5 m")
        if (
            self.points is not None
            and self.points.shape == points.shape
            and np.allclose(self.points, points, rtol=0.0, atol=1e-8)
        ):
            return False
        points.flags.writeable = False
        self.points = points
        self.version += 1
        return True

    def target(self, body, lookahead=3.0, arrival_tolerance=0.5):
        """把机体位置投影到路径并返回前视局部目标。"""
        if self.points is None:
            raise ValueError("waiting_global_path")
        p, arc, projected, remaining, distance = remaining_reference(self.points, body)
        selected = min(float(arc[-1]), projected + lookahead)
        target = np.array([np.interp(selected, arc, p[:, axis]) for axis in range(3)])
        return target, dict(
            projected_arc_m=projected,
            remaining_arc_m=remaining,
            total_length_m=float(arc[-1]),
            local_target_arc_m=selected,
            projection_distance_m=distance,
            lookahead_m=lookahead,
            local_target=target.tolist(),
            final_goal_eligible=remaining <= arrival_tolerance,
        )


def path_points_world(message, lookup_transform):
    """Read nav_msgs/Path duck types, transforming each distinct header only once.

    lookup_transform(source_frame, stamp) returns a world<-source Transform.
    Incoming XYZ already represents body height. Never add a body offset.
    """
    points = []
    transforms = {}
    for pose in message.poses:
        header = pose.header if pose.header.frame_id else message.header
        frame = header.frame_id or "world"
        p = pose.pose.position
        xyz = np.array([p.x, p.y, p.z], dtype=float)
        if frame != "world":
            stamp = header.stamp
            key = frame, stamp.sec, stamp.nanosec
            if key not in transforms:
                value = lookup_transform(frame, stamp)
                q, t = value.rotation, value.translation
                transforms[key] = (rotation([q.x, q.y, q.z, q.w]), np.array([t.x, t.y, t.z]))
            matrix, translation = transforms[key]
            xyz = matrix @ xyz + translation
        points.append(xyz)
    result = np.asarray(points, dtype=float).reshape(-1, 3)
    # Validate before replacing a live reference, as SCAN RollingReference::set does.
    sample_reference(result, spacing=0.1)
    return result


def path_message_is_current(stamp_ns, goal_stamp_ns, cancel_stamp_ns, have_goal, reference_stamp_ns=-1):
    """A delayed latched route must not resurrect a cancelled/replaced goal."""
    if stamp_ns:
        return stamp_ns > max(cancel_stamp_ns, reference_stamp_ns) and stamp_ns >= goal_stamp_ns
    return cancel_stamp_ns < 0 or have_goal
