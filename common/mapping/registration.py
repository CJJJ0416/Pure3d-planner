"""Timestamp-matched simulation registration, without changing the LIO TF tree."""
from collections import deque

import numpy as np

from Simulator.unitree_gazebo.scripts.frame_config import rotation_matrix


class PoseHistory:
    """Bounded pose history with translation and quaternion interpolation."""

    def __init__(self, duration=2.0, max_gap=0.2):
        self.duration, self.max_gap = duration, max_gap
        self.rows = deque(maxlen=4096)

    def add(self, stamp, position, quaternion):
        position, quaternion = np.asarray(position, float), np.asarray(quaternion, float)
        norm = np.linalg.norm(quaternion)
        if (
            position.shape != (3,)
            or quaternion.shape != (4,)
            or not np.isfinite(np.r_[stamp, position, quaternion]).all()
            or norm < 1e-6
        ):
            raise ValueError('Invalid registration pose')
        if self.rows and stamp <= self.rows[-1][0]:
            return False
        self.rows.append((float(stamp), position.copy(), quaternion / norm))
        while len(self.rows) > 2 and self.rows[1][0] < stamp - self.duration:
            self.rows.popleft()
        return True

    def at(self, stamp):
        """Interpolate bracketing poses. Never extrapolate a moving robot pose."""
        if not self.rows or not np.isfinite(stamp):
            return None
        stamps = [r[0] for r in self.rows]
        i = int(np.searchsorted(stamps, stamp))
        for j in (i, i - 1):
            if 0 <= j < len(stamps) and abs(stamps[j] - stamp) <= 1e-8:
                return self.rows[j][1:]
        if i == 0 or i == len(stamps):
            return None
        a, b = self.rows[i - 1], self.rows[i]
        if b[0] - a[0] > self.max_gap:
            return None
        u = (stamp - a[0]) / (b[0] - a[0])
        q0, q1 = a[2], b[2]
        dot = float(q0 @ q1)
        if dot < 0:
            q1, dot = -q1, -dot
        if dot > 0.9995:
            q = (1 - u) * q0 + u * q1
        else:
            angle = np.arccos(np.clip(dot, -1., 1.))
            q = (np.sin((1 - u) * angle) * q0 + np.sin(u * angle) * q1) / np.sin(angle)
        return (1 - u) * a[1] + u * b[1], q / np.linalg.norm(q)


def world_from_registered(lio_body, world_base):
    """T_world_camera = T_world_base(t) @ inverse(T_camera_body(t)).

    The public LIO body already includes the sensor mounting extrinsic.
    The same physical body origin is used by Gazebo base.
    """
    camera_position, camera_quaternion = lio_body
    world_position, world_quaternion = world_base
    rotation = rotation_matrix(world_quaternion) @ rotation_matrix(camera_quaternion).T
    translation = world_position - rotation @ camera_position
    return rotation, translation
