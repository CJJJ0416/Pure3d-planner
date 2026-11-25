"""Planning state and motion helpers shared by search, optimization and workers.

This module depends only on NumPy. Importing a state must not load the baseline
SLSQP controller, its evaluation scripts or ROS.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class State:
    """World XYZ [m], XY velocity [m/s], XY acceleration [m/s²], yaw [rad].

    yaw_rate is in rad/s. Workers exchange these fields through JSON.
    """

    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    yaw: float = 0.0
    yaw_rate: float = 0.0


def clip_norm(value, limit):
    """Limit the last-axis vector norm, keeping a zero vector unchanged."""
    value = np.asarray(value)
    length = np.linalg.norm(value, axis=-1, keepdims=True)
    return value * np.minimum(1.0, limit / np.maximum(length, 1e-12))


def arrival_ready(state, goal, status, config, arrival_speed=0.0, *, final=False):
    """Keep the existing XY arrival and terminal-hold rules for offline runs."""
    if np.linalg.norm(state.position[:2] - goal[:2]) > config.position_tolerance:
        return False
    if final or arrival_speed == 0.0:
        return status == "hold"
    return np.linalg.norm(state.velocity) <= arrival_speed and abs(state.yaw_rate) <= 1e-6


def motion_state(measured, previous, config):
    """把实测状态与上一轮执行状态平滑衔接为规划初值。"""
    velocity, acceleration, yaw_rate = np.zeros(2), np.zeros(2), measured.yaw_rate
    if previous is not None:
        feedback = config["local.velocity_feedback_weight"]
        velocity = (1.0 - feedback) * previous.velocity + feedback * measured.velocity
        acceleration = previous.acceleration.copy()
        yaw_rate = previous.yaw_rate
    elif np.linalg.norm(measured.velocity) >= config["local.stationary_speed_mps"]:
        velocity = measured.velocity.copy()
    return State(measured.position.copy(), velocity, acceleration, measured.yaw, yaw_rate)
