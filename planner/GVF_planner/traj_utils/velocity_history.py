"""Resume a sampled MPPI sequence at the current odometry time."""

from dataclasses import dataclass
import math

import numpy as np

from .mppi_velocity import VelocityPlan
from .support_motion import command_stays_on_support, match_body, step_on_support


@dataclass(frozen=True)
class PlanHistory:
    """按时间保存已执行轨迹与控制命令的历史。"""

    plan: VelocityPlan
    planned_sim: float
    received_sim: float
    received_wall: float
    start_yaw: float

    def sample(self, graph, body, yaw, body_height, now, sim, settings, command_period):
        """Return the current checked control and the suffix usable as a warm start."""
        dt = settings.dt_s
        controls = self.plan.controls
        elapsed = sim - self.planned_sim
        if (
            not 0.0 <= now - self.received_wall < settings.history_window_s
            or not 0.0 <= sim - self.received_sim < settings.history_window_s
            or elapsed < 0.0
            or elapsed + settings.command_lease_s > len(controls) * dt
        ):
            return "mppi_command_expired", None, None

        index = int(elapsed / dt)
        fraction = elapsed / dt - index
        reference = (1.0 - fraction) * self.plan.body_xyz[index] + fraction * self.plan.body_xyz[index + 1]
        expected_yaw = self.start_yaw + dt * (controls[:index, 2].sum() + fraction * controls[index, 2])
        turn = yaw - expected_yaw
        if (
            np.linalg.norm(body[:2] - reference[:2]) >= settings.max_position_drift_m
            or abs(math.atan2(math.sin(turn), math.cos(turn))) >= settings.max_heading_drift_rad
        ):
            return "mppi_history_pose_drift", None, None

        start = match_body(graph, body, body_height)
        if start < 0:
            return "mppi_command_lost_support", None, None
        # A control can be held for a full publication tick even when the next knot is closer.
        first_duration = (1.0 - fraction) * dt
        if first_duration < command_period and not command_stays_on_support(
            graph, body, yaw, start, controls[index], command_period
        ):
            return "mppi_command_lost_support", None, None

        xy, heading, node = body[None, :2], np.array([yaw]), np.array([start])
        valid = np.ones(1, dtype=bool)
        remaining = settings.command_lease_s
        for i in range(index, len(controls)):
            duration = min(remaining, first_duration if i == index else dt)
            xy, heading, node, _ = step_on_support(
                graph, xy, heading, node, controls[i : i + 1], duration, valid
            )
            if not valid[0]:
                return "mppi_command_lost_support", None, None
            remaining -= duration
            if remaining <= 1e-9:
                break

        warm = np.zeros_like(controls)
        warm[: len(controls) - index] = controls[index:]
        return "mppi_tracking", controls[index], warm
