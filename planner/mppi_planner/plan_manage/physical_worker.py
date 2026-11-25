"""Measured pose, CostNav motion feedback and staged spatial/MPPI planning."""

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import sys
from time import perf_counter, monotonic_ns

import numpy as np
import torch

from planner.mppi_planner.mppi_opt.config import Config
from planner.mppi_planner.plan_env.fields import GoalField
from planner.mppi_planner.mppi_opt.cost_field import load
from common.planning.native_search import native_log
from planner.mppi_planner.mppi_opt.controller import Options
from planner.mppi_planner.mppi_opt.online_controller import OnlineCostMPPI
from planner.mppi_planner.path_searching.global_reference import GlobalReference
from planner.mppi_planner.path_searching.guides import SpatialGuides
from planner.mppi_planner.plan_env.live_scene import LiveScene
from planner.mppi_planner.plan_env.start_access import (
    CostNavStartAccess,
    online_parameters,
    EntryScene,
    EntryField,
    EntryGoalField,
    EntryRawField,
)
from planner.mppi_planner.plan_manage.resources import FROZEN
from planner.mppi_planner.traj_utils.motion_state import State, motion_state


@dataclass
class GoalSelection:
    """Result of resolving a manual/global target against the observed map."""

    field: object = None
    position: np.ndarray | None = None
    guidance: str | None = None
    guide_match: dict | None = None
    error: str | None = None


class PhysicalPlanner:
    """常驻数值 worker：地图准备、空间前端与 MPPI 求解。"""

    def __init__(self, output, cost_limit=0.8):
        torch.set_num_threads(1)
        model, saved = load(FROZEN / "epoch_30.pt")
        self.model = model
        self.output = output
        self.online = online_parameters(cost_limit)
        self.cfg = replace(Config(), raw_limit=cost_limit, body_height=self.online["local.body_height_m"])
        self.scene = None
        self.controller = None
        self.cost_version = None
        self.version = None
        self.entry = CostNavStartAccess(self.online)
        self.previous_motion = None
        self.last_time = None
        self.guides = SpatialGuides()
        self.epoch = saved["epoch"]
        self.reference = GlobalReference()
        self.reference_key = None
        self.entry_revision = 0

    def _select_local_goal(self, state, navigation_goal, access):
        """Keep the native route, with optional Light guidance and initial access.

        A failed optional guide must not replace a validated native route. The
        initial connector may supply a short prefix before the observed map
        has enough support for a longer local exit.
        """
        selection = GoalSelection()
        exit_errors = ("no_reachable_local_exit", "no_local_goal_progress")
        try:
            selection.field, selection.position, selection.guidance = self.scene.local_goal_field(
                np.asarray(navigation_goal), state.position,
                start_cell=None if access is None else access.cell,
            )
            if access is None and selection.guidance == "local_exit" and self.guides.target is not None:
                try:
                    alternate, matched = self.scene.guided_goal_field(self.guides.target, state.position)
                except ValueError as error:
                    selection.guide_match = dict(
                        accepted=False, reason=str(error), kept_validated_route=True,
                        requested=self.guides.target.tolist(),
                    )
                else:
                    selection.field = alternate
                    selection.position = matched
                    selection.guidance = "light_spatial_exit"
                    selection.guide_match = dict(
                        accepted=True, requested=self.guides.target.tolist(), matched=matched.tolist(),
                    )
            if access is not None:
                selection.field = EntryGoalField(selection.field, access)
        except ValueError as error:
            if access is None and self.guides.target is not None and str(error) in exit_errors:
                try:
                    selection.field, selection.position = self.scene.guided_goal_field(
                        self.guides.target, state.position
                    )
                except ValueError as fallback_error:
                    selection.error = str(error)
                    selection.guide_match = dict(
                        accepted=False, reason=str(fallback_error), kept_validated_route=False,
                    )
                else:
                    selection.guidance = "light_spatial_exit"
                    selection.guide_match = dict(
                        accepted=True, requested=self.guides.target.tolist(),
                        matched=selection.position.tolist(),
                    )
            elif access is not None and str(error) in exit_errors:
                selection.position = access.anchor.copy()
                selection.field = EntryGoalField(
                    self.scene.goal_field(selection.position, state.position[2]), access
                )
                selection.guidance = "initial_attachment"
            else:
                selection.error = str(error)
        return selection

    def _planning_state(self, request):
        """Blend measured odometry with the previous executed motion state."""
        value = request["state"]
        measured = State(
            np.asarray(value["position"], dtype=float),
            np.asarray(value["velocity"], dtype=float),
            np.asarray(value["acceleration"], dtype=float),
            float(value["yaw"]), float(value["yaw_rate"]),
        )
        if request.get("execution_paused", False):
            self.previous_motion = None
        if (self.last_time is not None
                and not 0.0 <= request["time"] - self.last_time <= self.online["runtime.command_timeout_s"]):
            self.previous_motion = None
        execution = request.get('execution') or {}
        if (not request.get('execution_paused', False)
                and execution.get('command_gate') == 'publish_result'
                and execution.get('version') == request['version']
                and -.05 <= request['time']-execution.get('sim_time', -1e6) <= .2
                and 0 <= monotonic_ns()-execution.get('wall_ns', 0) <= 300_000_000):
            self.previous_motion = State(measured.position.copy(), np.asarray(execution['velocity_world']),
                np.asarray(execution['acceleration_world']), measured.yaw, float(execution['yaw_rate']))
        self.elapsed_steps = (1 if self.last_time is None else
                              max(0, int(np.floor((request['time']-self.last_time)/self.cfg.dt+1e-6))))
        state = motion_state(measured, self.previous_motion, self.online)
        self.last_time = request["time"]
        return measured, state

    def _load_cost(self, request, measured_position):
        """Rebuild map-dependent fields only when the cost version changes."""
        if request["cost_version"] == self.cost_version:
            return 0.0, 0.0
        with native_log(self.output / "native.log"):
            read_started = perf_counter()
            self.cloud = np.load(request["cost_path"], allow_pickle=False)
            npy_read_ms = 1000 * (perf_counter() - read_started)
            self.scene = LiveScene(self.cloud, measured_position, self.cfg)
        if self.controller is None:
            self.controller = OnlineCostMPPI(self.model, self.scene, cfg=self.cfg)
        else:
            self.controller.scene = self.scene
            self.controller.raw_field = GoalField(
                self.scene.cost, self.scene.origin, self.cfg.resolution, np.zeros(3), 0.0
            )
        self.cost_version = request["cost_version"]
        return self.scene.prepare_ms, npy_read_ms

    def step(self, request):
        """处理一次控制请求并返回预测、命令与诊断。"""
        began = perf_counter()
        # State feedback and map refresh do not depend on goal selection.
        measured, state = self._planning_state(request)
        prepare_ms, npy_read_ms = self._load_cost(request, measured.position)
        self.controller.execution_plan = None
        # Runtime requests explicitly opt into elapsed-time warm starting.
        # Existing offline callers retain the original one-step behavior.
        self.controller.warm_start_steps = self.elapsed_steps if 'execution' in request else 1
        version = request["version"]
        if version != self.version:
            self.controller.reset(version)
            self.scene.cache.clear()
            self.version = version
        goal = request.get("goal")
        reference_mode = request.get("reference_mode", "direct_goal")
        reference_info = None
        navigation_goal = goal
        if reference_mode == "global_path" and goal is not None:
            reference = request.get("reference")
            if reference is None:
                goal = navigation_goal = None
                reason = "waiting_global_path"
            else:
                key = (reference["version"], reference["path"])
                if key != self.reference_key:
                    self.reference.set(np.load(reference["path"], allow_pickle=False), expected_goal=goal)
                    self.reference_key = key
                navigation_goal, reference_info = self.reference.target(
                    measured.position, request.get("global_lookahead_m", 3.0), self.cfg.position_tolerance
                )
        # Configure spatial guidance and the one-way initial connector.
        local_goal = None
        guidance = None
        guide_match = None
        access = None
        if goal is not None and self.scene.has_graph:
            access = self.entry.update(
                self.scene, self.cloud, measured.position, navigation_goal, self.cost_version
            )
            revision = self.entry.terrain.access_state.revision
            if revision != self.entry_revision:
                self.controller.reset(version)
                self.entry_revision = revision
            if access is None:
                self.guides.update(self.entry.terrain, state, np.asarray(navigation_goal), self.cost_version)
                self.controller.guides = self.guides
            else:
                self.controller.guides = None
        view = self.scene if access is None else EntryScene(self.scene, access)
        self.controller.scene = view
        self.controller.raw_field = GoalField(view.cost, view.origin, self.cfg.resolution, np.zeros(3), 0.0)
        if access is not None:
            self.controller.raw_field = EntryRawField(self.controller.raw_field, access)
        self.controller.model = (
            self.model if access is None else EntryField(self.model, access, state.position)
        )
        # Resolve a target on the current map before invoking the optimizer.
        if goal is not None:
            goal = np.asarray(goal, dtype=float)
            if not np.isfinite(goal).all():
                goal = None
                reason = "goal_rejected_nonfinite"
            else:
                before = perf_counter()
                selection = self._select_local_goal(state, navigation_goal, access)
                field, local_goal = selection.field, selection.position
                guidance, guide_match = selection.guidance, selection.guide_match
                if selection.error is not None:
                    goal = None
                    reason = selection.error
                prepare_ms += 1000 * (perf_counter() - before)
        else:
            if not (reference_mode == "global_path" and request.get("goal") is not None):
                reason = "waiting_goal" if version == 0 else "cancelled"
        # An absent/rejected goal follows the existing validated brake branch.
        if goal is not None:
            self.controller.cfg = self.cfg
            next_state, info = self.controller.solve(
                state,
                local_goal,
                field,
                manual_goal=goal,
                prefix_tolerance=self.online["local.support_tolerance_m"],
                manual_goal_eligible=reference_info is None or reference_info["final_goal_eligible"],
            )
            acceleration = next_state.acceleration
            self.previous_motion = (
                None
                if request.get("execution_paused", False) or info["status"] == "braking_infeasible"
                else next_state
            )
        else:
            brake = self.controller.brake_controls(state)
            if np.linalg.norm(state.velocity) <= 0.04:
                command = np.zeros(3)
                predicted = state.position[None]
                acceleration = np.zeros(2)
            elif brake is not None and self.controller.validity(state, brake[None])[0][0]:
                _, command, predicted = self.controller.selected_step(state, brake)
                acceleration = brake[0, :2]
            else:
                command = np.zeros(3)
                predicted = state.position[None]
                acceleration = np.zeros(2)
                reason = "braking_infeasible"
            info = dict(
                status=reason,
                command=command,
                predicted=predicted,
                candidates=[],
                timings={},
                valid_samples=0,
            )
            self.previous_motion = None
        # JSON protocol fields stay at the worker boundary.
        info["command"] = np.asarray(info["command"]).tolist()
        info["predicted"] = np.asarray(info["predicted"]).tolist()
        info["acceleration"] = np.asarray(acceleration).tolist()
        info['execution_plan'] = self.controller.execution_plan
        info['state_time'] = request['time']
        info['state_stamp'] = request.get('state_stamp', request['time'])
        info["version"] = version
        info["prepare_ms"] = prepare_ms
        info["npy_read_ms"] = npy_read_ms
        info["worker_ms"] = 1000 * (perf_counter() - began)
        info["epoch"] = self.epoch
        info["cost_version"] = self.cost_version
        info["source"] = "online_trav_cost"
        info["cost_limit"] = self.cfg.raw_limit
        info["map_ready"] = True
        info["low_cost_cells"] = int((self.scene.cost <= self.cfg.raw_limit).sum())
        info["local_goal"] = None if local_goal is None else local_goal.tolist()
        info["guidance"] = guidance
        info["guide_match"] = guide_match
        info["reference_mode"] = reference_mode
        info["reference_version"] = request.get("reference_version", 0)
        info["global_reference"] = reference_info
        info.setdefault("manual_goal_eligible", reference_mode != "global_path")
        info["start_exemption"] = self.entry.record()
        info['start_exemption']['active'] = access is not None
        if access is not None:
            info['start_exemption'].update(access.record())
        info["motion_state"] = dict(
            policy="CostNav-MPC executed state with odometry feedback",
            feedback=self.online["local.velocity_feedback_weight"],
            measured_velocity=measured.velocity.tolist(),
            planning_velocity=state.velocity.tolist(),
        )
        return info


def main():
    """命令行入口：启动常驻物理 MPPI worker。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cost-limit", type=float, default=0.8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    planner = PhysicalPlanner(args.output, args.cost_limit)
    print(
        json.dumps(
            dict(
                ready=True,
                epoch=planner.epoch,
                options=asdict(Options()),
                online_interface={
                    k: planner.online[k]
                    for k in (
                        "terrain.cost_limit",
                        "local.body_height_m",
                        "local.start_blind_radius_m",
                        "local.start_height_window_m",
                        "local.support_tolerance_m",
                        "local.velocity_feedback_weight",
                        "local.stationary_speed_mps",
                    )
                },
            )
        ),
        flush=True,
    )
    for line in sys.stdin:
        try:
            result = planner.step(json.loads(line))
        except Exception as error:
            result = dict(error=str(error), command=[0.0, 0.0, 0.0])
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
