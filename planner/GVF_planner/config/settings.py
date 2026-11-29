"""Load and validate the GVF planner's local runtime configuration."""

from dataclasses import dataclass
from pathlib import Path
import re
import warnings

import numpy as np
import yaml

from .field_settings import DEFAULT_FIELD_SETTINGS, FieldSettings

CONFIG_PATH = Path(__file__).with_name("mppi.yaml")
GVF_CONFIG_PATH = Path(__file__).with_name("gvf.yaml")


@dataclass(frozen=True)
class VelocitySettings:
    """MPPI 采样、速度/加速度约束和执行周期参数。"""

    dt_s: float
    steps: int
    samples: int
    rounds: int
    nominal_speed_mps: float
    command_lease_s: float
    max_plan_age_s: float
    history_window_s: float
    history_switch_weight: float
    cost_history_window_s: float
    cost_history_weight: float
    max_position_drift_m: float
    max_heading_drift_rad: float
    temperature: float
    max_velocity: np.ndarray
    max_acceleration: np.ndarray
    max_jerk: np.ndarray
    velocity_noise: np.ndarray
    yaw_gain: float
    yaw_tracking_weight: float
    yaw_terminal_weight: float
    yaw_first_step_weight: float
    rollout_height_weight: float = 2.0

    def __post_init__(self):
        for key in ("max_velocity", "max_acceleration", "max_jerk", "velocity_noise"):
            value = np.asarray(getattr(self, key), dtype=float)
            if value.shape != (3,) or not np.isfinite(value).all() or np.any(value <= 0.0):
                raise ValueError(f"mppi.{key} must contain three positive finite values")
            value.setflags(write=False)
            object.__setattr__(self, key, value)
        for key, minimum in (("steps", 2), ("samples", 4), ("rounds", 1)):
            value = getattr(self, key)
            if type(value) is not int or value < minimum:
                raise ValueError(f"mppi.{key} must be an integer of at least {minimum}")
        for key in (
            "dt_s",
            "nominal_speed_mps",
            "command_lease_s",
            "max_plan_age_s",
            "history_window_s",
            "cost_history_window_s",
            "max_position_drift_m",
            "max_heading_drift_rad",
            "temperature",
            "yaw_gain",
        ):
            value = getattr(self, key)
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"mppi.{key} must be positive and finite")
        for key in (
            "yaw_tracking_weight",
            "yaw_terminal_weight",
            "yaw_first_step_weight",
            "history_switch_weight",
            "rollout_height_weight",
        ):
            value = getattr(self, key)
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"mppi.{key} must be nonnegative and finite")
        if not 0.0 <= self.cost_history_weight <= 1.0:
            raise ValueError("mppi.cost_history_weight must be between zero and one")


@dataclass(frozen=True)
class GvfSettings:
    """GVF 总配置：坐标系、话题、机身高度、代价场与速度参数。"""

    frame: str
    odom_topic: str
    odom_child_frame: str
    body_height_m: float
    manual_goal_topic: str
    cost_cloud_topic: str
    cost_box_topic: str
    cmd_vel_topic: str
    velocity: VelocitySettings
    field: FieldSettings = DEFAULT_FIELD_SETTINGS
    risk_device: str = "cpu"


def load_settings(path=CONFIG_PATH):
    """读取 YAML 并构造/校验 GvfSettings。"""
    data = yaml.safe_load(Path(path).read_text())
    gvf_options = yaml.safe_load(GVF_CONFIG_PATH.read_text())
    if not isinstance(gvf_options, dict):
        raise ValueError(f"Expected a YAML mapping in {GVF_CONFIG_PATH}")
    motion_options = dict(data["mppi"])
    risk_options = data.get("risk", {})
    if not isinstance(risk_options, dict):
        raise ValueError("risk must be a YAML mapping")
    retired = {
        "goal_height_weight",
        "height_priority_gap_m",
        "height_min_progress_cells",
        "xy_guidance_run_m",
        "path_height_weight_m",
        "path_height_deadband_m",
        "goal_channel_min_gain_m",
        "goal_channel_step_m",
        "frontier_min_unknown_cells",
    }
    obsolete = sorted(retired & (gvf_options.keys() | motion_options.keys()))
    if obsolete:
        warnings.warn(
            "GVF ignores retired goal-field settings: "
            + ", ".join(obsolete)
            + ". Use goal_terminal_height_weight in gvf.yaml.",
            UserWarning,
            stacklevel=2,
        )
    if "rollout_height_weight" in gvf_options:
        motion_options.setdefault("rollout_height_weight", gvf_options.pop("rollout_height_weight"))
    gvf_options = {key: value for key, value in gvf_options.items() if key not in retired}
    motion_options = {key: value for key, value in motion_options.items() if key not in retired}
    shared = ("cost_history_window_s", "cost_history_weight")
    field = FieldSettings(
        **{**gvf_options, **{key: motion_options[key] for key in shared if key in motion_options}}
    )
    cells = 6.0 / field.resolution_m
    if cells < 1 or not np.isclose(cells, round(cells), rtol=0.0, atol=1e-6):
        raise ValueError("gvf.resolution_m must divide the 6 m Entry XY box")
    motion_options.update({key: getattr(field, key) for key in shared})
    settings = GvfSettings(
        data["frames"]["planning_frame"],
        data["odom"]["topic"],
        data["odom"]["child_frame"],
        data["robot"]["body_height_m"],
        data["topics"]["manual_goal"],
        data["topics"]["cost_cloud"],
        data["topics"]["cost_box"],
        data["topics"]["cmd_vel"],
        VelocitySettings(**motion_options),
        field,
        risk_options.get("device", "cpu"),
    )
    keys = (
        "frame",
        "odom_topic",
        "odom_child_frame",
        "manual_goal_topic",
        "cost_cloud_topic",
        "cost_box_topic",
        "cmd_vel_topic",
    )
    if any(not isinstance(getattr(settings, k), str) or not getattr(settings, k).strip() for k in keys):
        raise ValueError("GVF topics and frames must be nonempty strings")
    if not np.isfinite(settings.body_height_m) or settings.body_height_m <= 0.0:
        raise ValueError("robot.body_height_m must be positive and finite")
    if not isinstance(settings.risk_device, str) or not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", settings.risk_device):
        raise ValueError("risk.device must be cpu, cuda or cuda:<index>")
    return settings


DEFAULT_SETTINGS = load_settings()
