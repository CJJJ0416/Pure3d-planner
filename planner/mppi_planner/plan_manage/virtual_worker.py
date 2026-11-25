"""Persistent virtual odom worker for the independent MPPI experiment."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from planner.mppi_planner.mppi_opt.config import Config
from planner.mppi_planner.plan_env.fields import Scene
from planner.mppi_planner.mppi_opt.cost_field import load
from common.planning.native_search import native_log
from planner.mppi_planner.mppi_opt.controller import CostMPPI, Options
from planner.mppi_planner.traj_utils.motion_state import State, arrival_ready


class VirtualRobot:
    """Own virtual motion and goal lifecycle, using MPPI as the only solver."""

    def __init__(self, folder, checkpoint, start, options=Options()):
        self.folder = folder
        self.cfg = Config()
        torch.set_num_threads(1)
        with native_log(folder / "native.log"):
            self.scene = Scene(folder / "map.npz", self.cfg)
        self.model, self.saved = load(checkpoint)
        self.controller = CostMPPI(self.model, self.scene, cfg=self.cfg, options=options)
        self.initial = np.asarray(start, dtype=float)
        if self.scene.raw([self.initial[:2]])[0] > self.cfg.raw_limit + 1e-7:
            raise ValueError("Initial virtual odom is not in low cost")
        self.journal = (folder / "trajectory.jsonl").open("a", buffering=1)
        self.reset()
        self.detail_journal = (folder / "mppi_predictions.jsonl").open("a", buffering=1)
        self.controller_options = asdict(options)

    def reset(self):
        """复位虚拟机器人与控制器热启动状态。"""
        self.state = State(self.initial.copy(), np.zeros(2), np.zeros(2))
        self.goal = None
        self.active = False
        self.paused = False
        self.time = 0.0
        self.dwell = 0
        self.seq = 0
        self.status = "waiting_goal"
        self.predicted = self.initial[None]
        self.best = float("inf")
        self.stale = 0
        self.controller.reset()

    def set_goal(self, xyz, seq):
        """设置虚拟机器人目标并更新序号。"""
        self.goal = np.r_[np.asarray(xyz, dtype=float)[:2], self.initial[2]]
        self.seq = int(seq)
        self.active = False
        self.paused = False
        self.dwell = 0
        self.controller.previous = None
        self.best = float("inf")
        self.stale = 0
        self.scene.cache.clear()
        self._validate_goal()
        self.controller.reset(seq)

    def _validate_goal(self):
        if not np.isfinite(self.goal).all() or self.scene.raw([self.goal[:2]])[0] > self.cfg.raw_limit + 1e-7:
            self.status = "goal_rejected_high_cost"
            return
        try:
            self.field = self.scene.goal_field(self.goal, self.state.position[2])
        except ValueError:
            self.status = "goal_rejected_height"
            return
        cell = np.rint((self.state.position[:2] - self.scene.origin) / self.cfg.resolution).astype(int)
        if not self.field.reachable[tuple(cell)]:
            self.status = "goal_unreachable"
            return
        self.active = True
        self.status = "moving"

    def brake(self):
        """Advance validated braking without evaluating the learned field."""
        state, config = self.state, self.cfg
        if (np.linalg.norm(state.velocity) < 1e-5
                and np.linalg.norm(state.acceleration) < 1e-4 and abs(state.yaw_rate) < 1e-6):
            state.velocity[:] = 0.0
            state.acceleration[:] = 0.0
            state.yaw_rate = 0.0
            return 0.0
        profile = self.controller.braking.solve(state.velocity, state.acceleration)
        if profile is None:
            self.paused = True
            self.status = "control_infeasible"
            return 0.0
        acceleration = profile["acceleration"][0]
        velocity = profile["velocity"][1]
        position = state.position[:2] + (state.velocity + velocity) * config.dt / 2
        sweep = state.position[:2] + np.linspace(0, 1, 10)[:, None] * (position - state.position[:2])
        if self.scene.raw(sweep).max() > config.raw_limit + 1e-7:
            self.paused = True
            self.status = "simulation_paused_cost_boundary"
            return 0.0
        yaw_rate = state.yaw_rate + np.clip(
            -state.yaw_rate, -config.yaw_acceleration * config.dt, config.yaw_acceleration * config.dt
        )
        self.state = State(
            np.r_[position, state.position[2]], velocity, acceleration,
            state.yaw + (state.yaw_rate + yaw_rate) * config.dt / 2, yaw_rate,
        )
        self.time += config.dt
        return 0.0

    def _advance(self):
        """Solve one active step and update arrival/stall bookkeeping."""
        previous = self.state
        state, info = self.controller.solve(previous, self.goal, self.field)
        sweep = previous.position[:2] + np.linspace(0, 1, 10)[:, None] * (
            state.position[:2] - previous.position[:2]
        )
        if info["status"] == "braking_infeasible" or self.scene.raw(sweep).max() > self.cfg.raw_limit + 1e-7:
            self.active = False
            self.status = "simulation_paused_invalid_step"
            self.paused = True
            return 0.0, None
        self.state = state
        self.time += self.cfg.dt
        self.predicted = info["predicted"]
        remaining = float(info["remaining"])
        self.status = info["status"]
        self.dwell = self.dwell + 1 if arrival_ready(state, self.goal, info["status"], self.cfg, final=True) else 0
        if remaining < self.best - 0.02:
            self.best = remaining
            self.stale = 0
        else:
            self.stale += 1
        if self.dwell >= round(self.cfg.dwell / self.cfg.dt):
            self.active = False
            self.status = "goal_reached"
        elif self.stale >= 80:
            self.active = False
            self.status = "stalled_move_goal_to_replan"
        return info["total_ms"], remaining

    def step(self, message):
        """执行一次虚拟控制步并返回状态/诊断。"""
        began = perf_counter()
        action = message.get("action", "step")
        if action == "reset":
            self.reset()
        if action == "cancel":
            self.active = False
            self.status = "cancelled"
            self.controller.previous = None
        if "goal" in message:
            self.set_goal(message["goal"], message["seq"])
        compute_ms, remaining = 0.0, None
        if self.active:
            compute_ms, remaining = self._advance()
        elif not self.paused:
            self.brake()
        state = self.state
        cosine, sine = np.cos(state.yaw), np.sin(state.yaw)
        command = np.r_[np.array([[cosine, sine], [-sine, cosine]]) @ state.velocity, state.yaw_rate]
        result = dict(
            position=state.position.tolist(), velocity=state.velocity.tolist(),
            acceleration=state.acceleration.tolist(), yaw=float(state.yaw), yaw_rate=float(state.yaw_rate),
            command=command.tolist(), goal=None if self.goal is None else self.goal.tolist(), goal_seq=self.seq,
            predicted=self.predicted.tolist(), virtual_time=self.time, status=self.status,
            active=self.active, paused=self.paused, remaining=remaining, compute_ms=compute_ms,
            roundtrip_ms=1000 * (perf_counter() - began), epoch=self.saved["epoch"],
        )
        self.journal.write(json.dumps(result, allow_nan=False) + "\n")
        info = self.controller.last_info
        # Cancellation must remove candidate paths, rather than display a stale
        # proposal while this worker is braking.
        if self.active or result["status"] in ("hold", "goal_braking", "goal_reached"):
            for key in (
                "candidates",
                "selected_group",
                "selected_score",
                "valid_samples",
                "rejected",
                "timings",
                "encode_count",
                "solver_message",
            ):
                if key in info:
                    result[key] = info[key]
        else:
            result["candidates"] = []
            self.predicted = self.state.position[None]
            result["predicted"] = self.predicted.tolist()
        result["backend"] = "grouped_mppi" if self.controller.options.groups == 8 else "single_mppi"
        result["encode_count"] = self.controller.encode_count
        result["options"] = self.controller_options
        self.detail_journal.write(json.dumps(result, allow_nan=False) + "\n")
        return result


def main():
    """命令行入口：启动虚拟 odom 数值 worker。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--start", type=float, nargs=3, required=True)
    parser.add_argument("--groups", type=int, choices=[1, 8], default=8)
    args = parser.parse_args()
    robot = VirtualRobot(args.folder, args.checkpoint, args.start, Options(groups=args.groups))
    print(
        json.dumps(
            dict(ready=True, epoch=robot.saved["epoch"], start=args.start, options=robot.controller_options)
        ),
        flush=True,
    )
    try:
        for line in sys.stdin:
            try:
                result = robot.step(json.loads(line))
            except Exception as error:
                result = dict(error=str(error))
            print(json.dumps(result, allow_nan=False), flush=True)
    finally:
        robot.detail_journal.close()
        robot.journal.close()


if __name__ == "__main__":
    main()
