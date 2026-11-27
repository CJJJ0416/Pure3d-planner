"""Schedule MPPI solves and select a command checked on the latest support graph."""

from concurrent.futures import Future
from typing import NamedTuple

from ..traj_utils.support_motion import match_body
from ..traj_utils.velocity_history import PlanHistory
from .observations import CostSnapshot

STOP_TWIST = (0.0, 0.0, 0.0)
NO_REACHABLE_TARGET = frozenset(
    ("mppi_no_reachable_frontier", "mppi_no_reachable_exit", "mppi_no_reachable_target")
)


class VelocityRequest(NamedTuple):
    """一次速度规划请求及其 future/generation。"""

    future: Future
    generation: int
    started_wall: float
    started_sim: float
    yaw: float
    snapshot: CostSnapshot


class PlannedVelocity(NamedTuple):
    """已完成的 MPPI 速度计划与轨迹历史。"""

    history: PlanHistory
    snapshot: CostSnapshot


class VelocityExecution:
    """调度 MPPI 求解、选择命令并维护执行状态。"""

    def __init__(self, pool, solver, body_height, motion, command_period):
        self.pool = pool
        self.solver = solver
        self.body_height = body_height
        self.motion = motion
        self.command_period = command_period
        self.pending = None
        self.next_solve = 0.0
        self.clear_plan()

    def clear_plan(self):
        """清空当前/候选/失败计划与上一条命令。"""
        self.active = self.candidate = self.failure = self.last_command = None

    def reset(self):
        # Keep an in-flight request until polled, since it still occupies the worker.
        """复位速度执行状态。"""
        self.clear_plan()
        self.next_solve = 0.0

    def take_completed(self):
        """取出已完成的速度规划结果。"""
        if self.pending is None or not self.pending.future.done():
            return None
        request, self.pending = self.pending, None
        return request

    def diagnostics(self):
        """导出速度计划与执行诊断。"""
        if self.active is None:
            return None
        history, snapshot = self.active
        guidance = history.plan.guidance
        return {
            "cost_stamp": snapshot.stamp,
            "input_goal_xyz": guidance.input_goal_xyz.tolist(),
            "terminal_kind": guidance.terminal_kind,
            "terminal_support_xyz": guidance.terminal_support_xyz.tolist(),
            "path_end_support_xyz": guidance.path_end_support_xyz.tolist(),
        }

    def receive(self, request, snapshot, generation, now, sim):
        """接收并校验新的速度规划结果。"""
        if request.generation != generation:
            return
        max_age = self.motion.max_plan_age_s
        if now - request.started_wall >= max_age or not 0.0 <= sim - request.started_sim < max_age:
            self.failure = "mppi_replan_stale"
            return
        phase, result = request.future.result()
        if result is None:
            if request.snapshot.stamp == snapshot.stamp and phase in NO_REACHABLE_TARGET:
                self.clear_plan()
            self.failure = phase
            return
        # A replan was solved while the previous command was moving the robot.
        execution_start = request.started_sim if self.active is not None else sim
        history = PlanHistory(result, execution_start, sim, now, request.yaw)
        self.candidate = PlannedVelocity(history, request.snapshot)

    def select_command(self, snapshot, odom, now, sim):
        """选择当前应执行的速度命令与阶段。"""
        phase = self.failure or "mppi_waiting_for_plan"
        newest, self.candidate = self.candidate, None
        # Try the new solve first, then the checked suffix of the active plan.
        for plan in (newest, self.active):
            if plan is None:
                continue
            history = plan.history
            reason, command, warm = history.sample(
                snapshot.graph,
                odom.body,
                odom.yaw,
                self.body_height,
                now,
                sim,
                self.motion,
                self.command_period,
            )
            if command is None:
                self.failure = phase = reason
                continue
            self.active = plan
            is_new = plan is newest
            if is_new:
                self.failure = None
            using_history = (
                self.failure is not None or now - history.received_wall >= self.motion.command_lease_s
            )
            phase = "mppi_tracking_history" if using_history else "mppi_tracking"
            self.last_command = command
            return command, warm, phase, is_new
        if self.active is not None:
            self.clear_plan()
            self.failure = phase
        return STOP_TWIST, None, phase, False

    def schedule(self, snapshot, odom, targets, generation, warm, now, sim, debug):
        """按周期向线程池提交下一次 MPPI 求解。"""
        if self.pending is not None or now < self.next_solve:
            return
        start_node = match_body(snapshot.graph, odom.body, self.body_height)
        if start_node < 0:
            return
        task = self.pool.submit(
            self.solver.solve,
            snapshot.graph,
            targets,
            odom.body,
            odom.yaw,
            odom.twist,
            snapshot.bounds,
            warm,
            debug,
            cost_stamp=snapshot.stamp,
            previous_command=self.last_command,
            start_node=start_node,
        )
        self.pending = VelocityRequest(task, generation, now, sim, odom.yaw, snapshot)
        self.next_solve = now + self.motion.dt_s
