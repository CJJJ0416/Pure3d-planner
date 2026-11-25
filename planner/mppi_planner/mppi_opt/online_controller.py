"""Light spatial guidance with distinct manual-goal and prefix completion."""

import numpy as np

from planner.mppi_planner.mppi_opt.controller import CostMPPI


class OnlineCostMPPI(CostMPPI):
    """在线 MPPI：叠加空间引导、人工终点和前缀制动语义。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.guides = None

    def direction_seeds(self, state, field):
        """在基础方向初值上合并 Light 空间路线提供的分组初值。"""
        seeds, desired_yaw = super().direction_seeds(state, field)
        if self.guides is not None:
            for i, path in enumerate(self.guides.select_paths(state, desired_yaw)):
                if path is not None:
                    seed = self.guides.seed(self, state, path, seeds[i])
                    if seed is not None:
                        seeds[i] = seed
        return seeds, desired_yaw

    def validity(self, state, controls, rollout=None):
        """在基础约束上追加人工终点/前缀制动相关的有效性检查。"""
        valid, limits, raw, swept = super().validity(state, controls, rollout)
        access = getattr(self.scene, "access", None)
        if access is not None:
            paths = self.rollout(state, controls)[0] if rollout is None else rollout[0]
            limits["start_connection"] = access.valid_paths(state.position, paths)
            valid &= limits["start_connection"]
        return valid, limits, raw, swept

    def goal_distance(self, state, goal):
        # XY coincidence on a different floor is never manual-goal arrival.
        """按完整 XYZ 或人工终点计算目标距离。"""
        return float(np.linalg.norm(state.position - goal))

    def solve(
        self, state, goal, field, *, manual_goal=None, prefix_tolerance=0.08, manual_goal_eligible=True
    ):
        """带人工终点、前缀容差和制动状态在线求解控制序列。"""
        manual_goal = np.asarray(goal if manual_goal is None else manual_goal, dtype=float)
        goal = np.asarray(goal, dtype=float)
        manual_error = self.goal_distance(state, manual_goal)
        prefix_error = self.goal_distance(state, goal)
        manual_target = manual_goal_eligible and bool(np.linalg.norm(goal - manual_goal) < 1e-6)
        manual_close = manual_goal_eligible and manual_error <= self.cfg.position_tolerance
        prefix_end = not manual_target and not manual_close and prefix_error <= prefix_tolerance
        # Intermediate targets supply a distance field without the terminal
        # brake branch or its near-terminal velocity penalty. At an exhausted
        # observed prefix retain validated braking, but never report arrival.
        terminal = manual_target or manual_close or prefix_end
        target = manual_goal if manual_close else goal
        next_state, info = super().solve(state, target, field, terminal=terminal)
        reason = None
        if prefix_end and info["status"] in ("hold", "goal_braking"):
            settled = np.linalg.norm(next_state.velocity) <= self.cfg.arrival_speed_tolerance
            info["status"] = "waiting_prefix_cost" if settled else "prefix_braking"
            info["solver_message"] = "observed prefix exhausted; manual goal retained, waiting for extension"
            reason = "prefix_exhausted"
        elif info["status"] in ("hold", "goal_braking"):
            reason = "manual_goal"
        elif info["status"] in ("braking_fallback", "braking_infeasible"):
            reason = "no_valid_trajectory"
        info.update(
            planner_goal_kind="manual_goal" if manual_target or manual_close else "local_prefix",
            manual_goal=manual_goal.tolist(),
            manual_goal_error_m=manual_error,
            prefix_error_m=prefix_error,
            prefix_exhausted=prefix_end,
            stop_reason=reason,
            manual_goal_eligible=bool(manual_goal_eligible),
        )
        if self.guides is not None:
            info["light_guides"] = self.guides.report
            info["spatial_paths"] = [path.tolist() for path in self.guides.paths]
            info["spatial_anchors"] = [path[-1].tolist() for path in self.guides.paths]
        return next_state, info
