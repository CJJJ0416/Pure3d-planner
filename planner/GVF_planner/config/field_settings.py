"""Runtime options shared by GVF's support, goal and risk fields."""

from dataclasses import dataclass, fields
from math import isfinite
from numbers import Real


@dataclass(frozen=True)
class FieldSettings:
    """代价场分辨率、层数、支持度与目标匹配阈值配置。"""

    resolution_m: float = 0.10
    slice_height_step_m: float = 0.50
    confirm_surfaces: bool = True
    surface_cluster_m: float = 0.025
    surface_neighbor_radius_cells: float = 1.7
    surface_plane_max_grade: float = 0.60
    surface_plane_residual_m: float = 0.015
    support_cost_limit: float = 0.80
    support_max_step_m: float = 0.30
    support_layer_switch_m: float = 0.20
    start_access_cost_limit: float = 0.80
    goal_cost_weight: float = 2.0
    goal_terminal_height_weight: float = 2.0
    goal_channel_min_gain_m: float = 0.15
    goal_channel_step_m: float = 0.015
    goal_match_xy_m: float = 0.12
    goal_match_z_m: float = 0.15
    goal_accept_xy_m: float = 0.18
    goal_accept_body_z_m: float = 0.15
    frontier_min_unknown_cells: int = 3
    cost_history_window_s: float = 0.80
    cost_history_weight: float = 0.35
    risk_clearance_m: float = 0.10
    risk_direction_gain: float = 0.80
    risk_direction_penalty_weight: float = 0.50
    risk_path_weight: float = 0.50
    risk_velocity_weight: float = 0.50
    risk_refresh_height_m: float = 0.05
    path_horizon_m: float = 1.50
    path_turn_weight: float = 0.05

    def __post_init__(self):
        if type(self.confirm_surfaces) is not bool:
            raise ValueError("gvf.confirm_surfaces must be a boolean")
        if type(self.frontier_min_unknown_cells) is not int or self.frontier_min_unknown_cells < 1:
            raise ValueError("gvf.frontier_min_unknown_cells must be a positive integer")
        for option in fields(self):
            if option.name == "confirm_surfaces":
                continue
            value = getattr(self, option.name)
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value < 0.0:
                raise ValueError(f"gvf.{option.name} must be finite and nonnegative")
        for key in (
            "resolution_m",
            "slice_height_step_m",
            "surface_cluster_m",
            "surface_neighbor_radius_cells",
            "start_access_cost_limit",
            "goal_channel_min_gain_m",
            "goal_channel_step_m",
            "cost_history_window_s",
            "risk_clearance_m",
            "path_horizon_m",
        ):
            if getattr(self, key) <= 0.0:
                raise ValueError(f"gvf.{key} must be positive")
        for key in ("support_cost_limit", "start_access_cost_limit", "cost_history_weight"):
            if getattr(self, key) > 1.0:
                raise ValueError(f"gvf.{key} must be between zero and one")


DEFAULT_FIELD_SETTINGS = FieldSettings()
