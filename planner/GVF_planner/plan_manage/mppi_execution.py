"""Resolve the current GVF target and produce a velocity plan for execution."""

from ..plan_env.cost_field.cost_history import CostHistory
from ..plan_env.cost_field.goal_value import select_goal_field
from ..traj_utils.mppi_velocity import plan_velocity
from ..traj_utils.support_motion import match_body


class MppiExecution:
    """One planning worker reuses C within the same observed map and stance height."""

    def __init__(self, worker, body_height, settings):
        self.worker = worker
        self.body_height = body_height
        self.settings = settings
        self.risk_context = None
        self.cost_history = CostHistory(settings.cost_history_window_s, settings.cost_history_weight)

    def solve(
        self,
        graph,
        targets,
        body,
        yaw,
        measured,
        bounds,
        warm,
        debug=False,
        *,
        cost_stamp=0,
        previous_command=None,
        start_node=None,
    ):
        """对给定支撑图/目标/状态执行一次 MPPI 求解。"""
        if start_node is None:
            start_node = match_body(graph, body, self.body_height)
        if start_node < 0:
            return "mppi_no_start_support", None
        score = self.cost_history.score(graph, cost_stamp)
        goal, target, failure = select_goal_field(
            graph,
            targets,
            body_height=self.body_height,
            bounds=bounds,
            start_node=start_node,
            node_cost=score,
        )
        if goal is None:
            return f"mppi_{failure}", None
        context = self.risk_context
        if (
            context is None
            or context[0] is not graph
            or abs(context[1] - body[2]) >= graph.tomo.field.risk_refresh_height_m
        ):
            risk = self.worker.query(graph, body, self.body_height, bounds)
            self.risk_context = graph, body[2], risk
        else:
            risk = context[2]
        plan = plan_velocity(
            graph,
            goal,
            risk,
            body,
            yaw,
            self.body_height,
            measured,
            warm=warm,
            debug=debug,
            settings=self.settings,
            previous_command=previous_command,
            target_xyz=target,
            start_node=start_node,
        )
        return ("mppi_velocity_ready" if plan is not None else "mppi_no_valid_rollout"), plan
