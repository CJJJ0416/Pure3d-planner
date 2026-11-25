"""ROS odom body twist to world state, with complete attitude rotation."""

import math
import numpy as np


def rotation(quaternion):
    """把四元数转换为 3×3 旋转矩阵。"""
    x, y, z, w = np.asarray(quaternion, dtype=float) / np.linalg.norm(quaternion)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def odom_values(message):
    """从 ROS Odometry 提取位置、速度、yaw 与角速度。"""
    pose, twist = message.pose.pose, message.twist.twist
    q = pose.orientation
    matrix = rotation([q.x, q.y, q.z, q.w])
    world_v = matrix @ np.array([twist.linear.x, twist.linear.y, twist.linear.z])
    world_w = matrix @ np.array([twist.angular.x, twist.angular.y, twist.angular.z])
    return dict(
        position=[pose.position.x, pose.position.y, pose.position.z],
        velocity=world_v[:2].tolist(),
        yaw=math.atan2(matrix[1, 0], matrix[0, 0]),
        yaw_rate=float(world_w[2]),
    )
