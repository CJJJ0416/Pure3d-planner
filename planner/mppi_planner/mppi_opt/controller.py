"""Grouped sampling MPC. One frozen field encoding, independent MPPI updates.

Configuration, fields, state and braking are owned by this planner.
"""

from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np
import torch

from planner.mppi_planner.mppi_opt.braking import BrakingQP
from planner.mppi_planner.mppi_opt.config import Config
from planner.mppi_planner.plan_env.fields import GoalField
from planner.mppi_planner.traj_utils.motion_state import State, clip_norm


@dataclass(frozen=True)
class Options:
    """MPPI 采样、分组、温度与噪声参数，并校验分组可整除。"""

    samples: int = 512
    groups: int = 8
    iterations: int = 2
    temperature: float = 1.0
    acceleration_noise: float = 0.3
    yaw_noise: float = 0.6
    correlation: float = 0.8
    seed: int = 821111

    def __post_init__(self):
        if self.groups not in (1, 8) or self.samples % self.groups or self.samples < max(16, self.groups * 4):
            raise ValueError("Use 1 or 8 groups, a divisible count >= 16 and >= 4 samples/group")
        if self.iterations < 1 or self.temperature <= 0 or not 0 <= self.correlation < 1:
            raise ValueError("Invalid sampling options")


class CostMPPI:
    """Encode once, sample/update each group, recheck, then execute one step.

    Controls have shape [samples, horizon, 3], with world XY acceleration and
    yaw acceleration in the last dimension. Position and velocity rollouts
    have shape [samples, horizon, 2]. The online subclass adds initial access,
    spatial guidance and the distinction between manual and prefix goals.
    """

    def __init__(self, model, scene, *, cfg=Config(), options=Options()):
        self.model = model.cpu().eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.scene, self.cfg, self.options = scene, cfg, options
        self.braking = BrakingQP(cfg)
        self.raw_field = GoalField(scene.cost, scene.origin, cfg.resolution, np.zeros(3), 0.0)
        self.reset()

    def reset(self, version=0):
        """清空热启动、随机数生成器和上一轮诊断信息。"""
        self.previous = None
        self.centers = None
        self.execution_plan = None
        self.warm_start_steps = 1
        self.rng = np.random.default_rng(self.options.seed + int(version))
        self.last_info = {}
        self.encode_count = 0

    def rollout(self, state, controls):
        """Integrate controls into world XY position/velocity, yaw rate and yaw."""
        dt = self.cfg.dt
        velocity = state.velocity + dt * np.cumsum(controls[..., :2], axis=1)
        before_v = np.concatenate(
            (np.broadcast_to(state.velocity, (len(controls), 1, 2)), velocity[:, :-1]), axis=1
        )
        position = state.position[:2] + np.cumsum((before_v + velocity) * dt / 2, axis=1)
        omega = state.yaw_rate + dt * np.cumsum(controls[..., 2], axis=1)
        before_w = np.concatenate((np.full((len(controls), 1), state.yaw_rate), omega[:, :-1]), axis=1)
        yaw = state.yaw + np.cumsum((before_w + omega) * dt / 2, axis=1)
        return position, velocity, omega, yaw

    def project(self, state, controls):
        """Limit acceleration and jerk without clipping or moving positions."""
        cfg = self.cfg
        answer = controls.copy()
        previous = np.broadcast_to(state.acceleration, (len(controls), 2)).copy()
        omega = np.full(len(controls), state.yaw_rate)
        for step in range(cfg.horizon):
            a = previous + clip_norm(answer[:, step, :2] - previous, cfg.jerk * cfg.dt)
            a = clip_norm(a, cfg.acceleration)
            answer[:, step, :2] = a
            alpha = np.clip(answer[:, step, 2], -cfg.yaw_acceleration, cfg.yaw_acceleration)
            alpha = np.clip(alpha, (-cfg.yaw_rate - omega) / cfg.dt, (cfg.yaw_rate - omega) / cfg.dt)
            answer[:, step, 2] = alpha
            omega += alpha * cfg.dt
            previous = a
        return answer

    def sweep(self, state, position):
        """Uniform <= 0.025m samples, including the current position."""
        previous = np.concatenate(
            (np.broadcast_to(state.position[:2], (len(position), 1, 2)), position[:, :-1]), axis=1
        )
        length = np.linalg.norm(position - previous, axis=-1)
        steps = np.maximum(1, np.ceil(length / 0.025).astype(int))
        # Each segment has identical samples in a batch and in isolation.
        # Pad shorter segments by repeating the endpoint, not by changing their
        # fractions when an unrelated trajectory increases the batch maximum.
        ratios = np.minimum(np.arange(steps.max() + 1)[None, None, :] / steps[:, :, None], 1.0)
        points = previous[:, :, None, :] + ratios[:, :, :, None] * (position - previous)[:, :, None, :]
        return self.scene.raw(points.reshape(-1, 2)).reshape(len(position), -1).max(axis=1)

    def validity(self, state, controls, rollout=None):
        """检查速度/加速度/jerk/角速度/cost 等约束并返回逐样本掩码。"""
        cfg = self.cfg
        p, v, w, yaw = self.rollout(state, controls) if rollout is None else rollout
        previous = np.concatenate(
            (np.broadcast_to(state.acceleration, (len(controls), 1, 2)), controls[:, :-1, :2]), axis=1
        )
        jerk = (controls[..., :2] - previous) / cfg.dt
        limits = {
            "speed": np.linalg.norm(v, axis=-1).max(axis=1) <= cfg.speed + 1e-6,
            "acceleration": np.linalg.norm(controls[..., :2], axis=-1).max(axis=1) <= cfg.acceleration + 1e-6,
            "jerk": np.linalg.norm(jerk, axis=-1).max(axis=1) <= cfg.jerk + 1e-6,
            "yaw_rate": np.abs(w).max(axis=1) <= cfg.yaw_rate + 1e-6,
            "yaw_acceleration": np.abs(controls[..., 2]).max(axis=1) <= cfg.yaw_acceleration + 1e-6,
            "finite": np.isfinite(controls).all(axis=(1, 2)) & np.isfinite(p).all(axis=(1, 2)),
        }
        raw, _ = self.raw_field.query(p.reshape(-1, 2))
        raw = raw.reshape(len(p), -1)
        swept = self.sweep(state, p)
        limits["cost"] = (raw.max(axis=1) <= cfg.raw_limit + 1e-7) & (swept <= cfg.raw_limit + 1e-7)
        valid = np.logical_and.reduce(list(limits.values()))
        return valid, limits, raw, swept

    def direction_seeds(self, state, field):
        """根据 cost 梯度生成八个方向的初值控制序列。"""
        cfg, n = self.cfg, self.cfg.horizon
        _, gradient = field.query([state.position[:2]])
        forward = -gradient[0]
        heading = np.arctan2(forward[1], forward[0]) if np.linalg.norm(forward) > 0.05 else state.yaw
        angles = heading + np.arange(8) * np.pi / 4
        desired = cfg.speed * np.c_[np.cos(angles), np.sin(angles)]
        velocity = np.broadcast_to(state.velocity, (8, 2)).copy()
        acceleration = np.broadcast_to(state.acceleration, (8, 2)).copy()
        seeds = np.zeros((8, n, 3))
        desired_yaw = state.yaw + (heading - state.yaw + np.pi) % (2 * np.pi) - np.pi
        yaw = np.full(8, state.yaw)
        omega = np.full(8, state.yaw_rate)
        for i in range(n):
            a = acceleration + clip_norm((desired - velocity) / 0.4 - acceleration, cfg.jerk * cfg.dt)
            a = clip_norm(a, cfg.acceleration)
            alpha = np.clip(2 * (desired_yaw - yaw) - 2 * omega, -cfg.yaw_acceleration, cfg.yaw_acceleration)
            alpha = np.clip(alpha, (-cfg.yaw_rate - omega) / cfg.dt, (cfg.yaw_rate - omega) / cfg.dt)
            yaw += omega * cfg.dt + 0.5 * alpha * cfg.dt**2
            omega += alpha * cfg.dt
            velocity += a * cfg.dt
            seeds[:, i, :2], seeds[:, i, 2] = a, alpha
            acceleration = a
        return seeds, desired_yaw

    def brake_controls(self, state):
        """调用制动 QP 生成满足角速度约束的停车控制序列。"""
        profile = self.braking.solve(state.velocity, state.acceleration)
        if profile is None:
            return None
        n = self.cfg.horizon
        controls = np.zeros((n, 3))
        controls[:, :2] = profile["acceleration"][:n]
        omega = state.yaw_rate
        for i in range(n):
            controls[i, 2] = np.clip(
                -omega / self.cfg.dt, -self.cfg.yaw_acceleration, self.cfg.yaw_acceleration
            )
            omega += controls[i, 2] * self.cfg.dt
        return controls

    def goal_distance(self, state, goal):
        """计算状态与目标在 XY 平面的欧氏距离。"""
        return float(np.linalg.norm(state.position[:2] - goal[:2]))

    def score(self, state, goal, field, encoded, controls, desired_yaw, timings, *, terminal=True):
        """对一组控制序列计算目标函数、代价积分与风险项。"""
        begin = perf_counter()
        trajectory = self.rollout(state, controls)
        p, v, w, yaw = trajectory
        timings["integration_ms"] += 1000 * (perf_counter() - begin)
        begin = perf_counter()
        valid, limits, raw, swept = self.validity(state, controls, trajectory)
        timings["validation_ms"] += 1000 * (perf_counter() - begin)
        begin = perf_counter()
        geodesic, _ = field.query(p.reshape(-1, 2))
        geodesic = geodesic.reshape(p.shape[:2])
        score = np.full(len(controls), np.inf)
        risk = np.full(len(controls), np.nan)
        margin = np.full(len(controls), np.nan)
        ids = np.flatnonzero(valid)
        if len(ids):
            query = np.zeros((1, len(ids) * self.cfg.horizon, 3), dtype=np.float32)
            query[0, :, :2] = (p[ids] - state.position[:2]).reshape(-1, 2)
            before = perf_counter()
            with torch.no_grad():
                distance, cost = self.model.query(encoded, torch.from_numpy(query))
            query_ms = 1000 * (perf_counter() - before)
            timings["network_query_ms"] += query_ms
            distance = distance.numpy().reshape(len(ids), -1)
            cost = cost.numpy().reshape(len(ids), -1)
            barrier = np.minimum(np.logaddexp(0.0, (0.03 - distance) / 0.05) ** 2, 100.0)
            previous = np.concatenate(
                (np.broadcast_to(state.acceleration, (len(ids), 1, 2)), controls[ids, :-1, :2]), axis=1
            )
            jerk = (controls[ids, :, :2] - previous) / self.cfg.dt
            # Keep each term identical to CostMPC.objective, including means over XY.
            loss = (
                geodesic[ids].mean(1)
                + 2 * geodesic[ids, -1]
                + 2 * cost.mean(1)
                + 0.15 * barrier.mean(1)
                + 10 * (np.maximum(raw[ids] - self.cfg.raw_limit, 0.0) ** 2).mean(1)
                + 0.03 * (controls[ids, :, :2] ** 2).mean((1, 2))
                + 0.002 * (jerk**2).mean((1, 2))
                + 0.05 * ((yaw[ids] - desired_yaw) ** 2).mean(1)
                + 0.01 * (w[ids] ** 2).mean(1)
                + 0.005 * (controls[ids, :, 2] ** 2).mean(1)
            )
            if terminal and float(field.query([state.position[:2]])[0][0]) < 1.2:
                loss += 0.5 * (v[ids, -1] ** 2).sum(1) + 0.2 * ((p[ids, -1] - goal[:2]) ** 2).sum(1)
            score[ids] = loss
            risk[ids] = cost.mean(1)
            margin[ids] = distance.min(1)
        timings["scoring_ms"] += 1000 * (perf_counter() - begin) - (query_ms if len(ids) else 0.0)
        return dict(
            controls=controls,
            trajectory=trajectory,
            score=score,
            valid=valid,
            limits=limits,
            raw_max=swept,
            risk=risk,
            margin=margin,
            geodesic=geodesic,
        )

    def selected_step(self, state, controls):
        """返回最优控制序列的首个控制量及其预测状态。"""
        p, v, w, yaw = self.rollout(state, controls[None])
        next_state = State(np.r_[p[0, 0], state.position[2]], v[0, 0], controls[0, :2], yaw[0, 0], w[0, 0])
        c, s = np.cos(state.yaw), np.sin(state.yaw)
        command = np.r_[np.array([[c, s], [-s, c]]) @ next_state.velocity, next_state.yaw_rate]
        # The selected trajectory is already validated. Export it without
        # changing any sampling, scoring or motion-limit parameter.
        self.execution_plan = dict(
            dt=self.cfg.dt,
            position=np.vstack((state.position, np.c_[p[0], np.full(self.cfg.horizon, state.position[2])])).tolist(),
            velocity_world=np.vstack((state.velocity, v[0])).tolist(),
            acceleration_world=np.vstack((state.acceleration, controls[:, :2])).tolist(),
            yaw_rate=np.r_[state.yaw_rate, w[0]].tolist(),
            controls=controls.tolist(),
            limits={key:getattr(self.cfg,key) for key in ('speed','acceleration','jerk','yaw_rate','yaw_acceleration')},
        )
        return next_state, command, np.c_[p[0], np.full(self.cfg.horizon, state.position[2])]

    def solve(self, state, goal, field, *, terminal=True):
        """执行分组 MPPI 迭代并选出最小目标函数的控制序列。"""
        began = perf_counter()
        self.execution_plan = None
        cfg, options = self.cfg, self.options
        timings = {
            key: 0.0
            for key in (
                "encode_ms",
                "sampling_ms",
                "integration_ms",
                "validation_ms",
                "network_query_ms",
                "scoring_ms",
                "update_ms",
                "selection_ms",
                "braking_ms",
            )
        }
        begin = perf_counter()
        brake = self.brake_controls(state)
        timings["braking_ms"] = 1000 * (perf_counter() - begin)
        current = float(field.query([state.position[:2]])[0][0])
        close = terminal and self.goal_distance(state, goal) <= cfg.position_tolerance
        if close and brake is not None:
            before_validation = perf_counter()
            valid, _, _, _ = self.validity(state, brake[None])
            timings["validation_ms"] += 1000 * (perf_counter() - before_validation)
            if valid[0]:
                next_state, command, predicted = self.selected_step(state, brake)
                settled = (
                    np.linalg.norm(state.velocity) < 1e-5
                    and np.linalg.norm(state.acceleration) < 1e-4
                    and abs(next_state.yaw_rate) < 1e-6
                )
                if settled:
                    next_state = State(state.position.copy(), np.zeros(2), np.zeros(2), state.yaw, 0.0)
                    command = np.zeros(3)
                self.previous = None
                info = dict(
                    status="hold" if settled else "goal_braking",
                    command=command,
                    predicted=predicted,
                    remaining=current,
                    candidates=[],
                    timings=timings,
                    encode_ms=0.0,
                    total_ms=1000 * (perf_counter() - began),
                    objective_evaluations=0,
                    solver_message="validated terminal braking",
                    valid_samples=0,
                    encode_count=self.encode_count,
                    selected_group=None,
                )
                self.last_info = info
                return next_state, info
        begin = perf_counter()
        with torch.no_grad():
            encoded = self.model.encode(torch.from_numpy(self.scene.patch(state.position)[None]))
        self.encode_count += 1
        timings["encode_ms"] = 1000 * (perf_counter() - begin)
        begin = perf_counter()
        seeds, desired_yaw = self.direction_seeds(state, field)
        if self.previous is None or self.centers is None:
            centers = seeds.copy() if options.groups == 8 else seeds[:1].copy()
        else:
            shift = min(max(int(self.warm_start_steps), 0), cfg.horizon)
            centers = np.concatenate((self.centers[:, shift:], np.repeat(self.centers[:, -1:], shift, axis=1)), axis=1)
        shift = min(max(int(self.warm_start_steps), 0), cfg.horizon)
        warm = None if self.previous is None else np.vstack((self.previous[shift:], np.repeat(self.previous[-1:], shift, axis=0)))
        timings["sampling_ms"] += 1000 * (perf_counter() - begin)
        count = options.samples // options.groups
        batches, labels = [], []
        rejected = {}
        for iteration in range(options.iterations):
            begin = perf_counter()
            noise = self.rng.normal(size=(options.samples, cfg.horizon, 3))
            for i in range(1, cfg.horizon):
                noise[:, i] = (
                    options.correlation * noise[:, i - 1] + np.sqrt(1 - options.correlation**2) * noise[:, i]
                )
            noise *= np.array([options.acceleration_noise, options.acceleration_noise, options.yaw_noise])
            noise *= 0.8**iteration
            controls = np.repeat(centers, count, axis=0) + noise
            for group in range(options.groups):
                offset = group * count
                controls[offset] = centers[group]
                controls[offset + 1] = seeds[group]
            if options.groups == 1:
                controls[1:9] = seeds
            controls[10 if options.groups == 1 else 2] = warm if warm is not None else seeds[0]
            if brake is not None:
                controls[11 if options.groups == 1 else 3] = brake
            controls = self.project(state, controls)
            timings["sampling_ms"] += 1000 * (perf_counter() - begin)
            batch = self.score(state, goal, field, encoded, controls, desired_yaw, timings, terminal=terminal)
            batches.append(batch)
            labels.append(np.repeat(np.arange(options.groups), count))
            for name, mask in batch["limits"].items():
                rejected[name] = rejected.get(name, 0) + int((~mask).sum())
            begin = perf_counter()
            for group in range(options.groups):
                ids = np.arange(group * count, (group + 1) * count)
                ids = ids[batch["valid"][ids]]
                if len(ids):
                    scores = batch["score"][ids]
                    weights = np.exp(-(scores - scores.min()) / options.temperature)
                    centers[group] = np.einsum("k,knd->nd", weights / weights.sum(), controls[ids])
            timings["update_ms"] += 1000 * (perf_counter() - begin)
        centers = self.project(state, centers)
        batches.append(
            self.score(state, goal, field, encoded, centers, desired_yaw, timings, terminal=terminal)
        )
        labels.append(np.arange(options.groups))
        self.centers = centers.copy()
        begin = perf_counter()
        controls = np.concatenate([b["controls"] for b in batches])
        scores = np.concatenate([b["score"] for b in batches])
        groups = np.concatenate(labels)
        order = np.argsort(scores, kind="stable")
        valid_ids = order[np.isfinite(scores[order])]
        candidates = []
        selected = None
        recheck_rejected = []
        for candidate in valid_ids:
            if self.validity(state, controls[candidate : candidate + 1])[0][0]:
                selected = int(candidate)
                break
            recheck_rejected.append(int(candidate))
        if recheck_rejected:
            valid_ids = valid_ids[~np.isin(valid_ids, recheck_rejected)]
        if selected is not None:
            u = controls[selected]
            next_state, command, predicted = self.selected_step(state, u)
            self.previous = u.copy()
            # Visualization never scans hundreds of near-identical paths. The
            # actual selected control still minimizes over every valid sample.
            group_best = [
                int(ids[0])
                for group in range(options.groups)
                if len(ids := valid_ids[groups[valid_ids] == group])
            ]
            display_ids = sorted(set(valid_ids[:32].tolist() + group_best), key=lambda i: scores[i])
            for candidate in display_ids:
                p, _, _, _ = self.rollout(state, controls[candidate : candidate + 1])
                xyz = np.c_[p[0], np.full(cfg.horizon, state.position[2])]
                # Require 0.25m separation over >= 0.4m of path from every displayed candidate.
                if candidates:
                    diverse = True
                    for other in candidates:
                        distance = np.linalg.norm(
                            xyz[:, None, :2] - np.asarray(other["path"])[None, :, :2], axis=-1
                        ).min(1)
                        lengths = np.linalg.norm(
                            np.diff(np.vstack((state.position[:2], xyz[:, :2])), axis=0), axis=1
                        )
                        if lengths[distance >= 0.25].sum() < 0.4:
                            diverse = False
                            break
                    if not diverse:
                        continue
                batch_index = next(
                    i
                    for i in range(len(batches))
                    if candidate < sum(len(b["score"]) for b in batches[: i + 1])
                )
                local = candidate - sum(len(b["score"]) for b in batches[:batch_index])
                b = batches[batch_index]
                candidates.append(
                    dict(
                        id=int(candidate),
                        group=int(groups[candidate]),
                        path=xyz.tolist(),
                        score=float(scores[candidate]),
                        selected=bool(candidate == selected),
                        goal_progress=float(current - b["geodesic"][local, -1]),
                        mean_risk=float(b["risk"][local]),
                        accumulated_risk=float(b["risk"][local] * cfg.horizon * cfg.dt),
                        min_risk_distance=float(b["margin"][local]),
                        raw_cost_max=float(b["raw_max"][local]),
                        length=float(
                            np.linalg.norm(
                                np.diff(np.vstack((state.position[:2], xyz[:, :2])), axis=0), axis=1
                            ).sum()
                        ),
                        status="valid",
                    )
                )
                if len(candidates) == 3:
                    break
            status, reason = "optimized", "grouped MPPI, selected valid minimum score"
        else:
            self.previous = None
            valid = brake is not None and bool(self.validity(state, brake[None])[0][0])
            if valid:
                next_state, command, predicted = self.selected_step(state, brake)
                status, reason = "braking_fallback", "no valid sampled motion, validated braking"
            else:
                next_state = state
                command = np.zeros(3)
                predicted = state.position[None]
                status, reason = (
                    "braking_infeasible",
                    "no valid sampled motion or braking, numerical simulation paused",
                )
        timings["selection_ms"] += 1000 * (perf_counter() - begin)
        info = dict(
            status=status,
            command=command,
            predicted=predicted,
            remaining=current,
            candidates=candidates,
            selected_group=None if selected is None else int(groups[selected]),
            selected_score=None if selected is None else float(scores[selected]),
            valid_samples=int(len(valid_ids)),
            rejected=rejected,
            timings=timings,
            recheck_rejected=len(recheck_rejected),
            options=asdict(options),
            encode_count=self.encode_count,
            encode_ms=timings["encode_ms"],
            total_ms=1000 * (perf_counter() - began),
            objective_evaluations=options.samples * options.iterations + options.groups,
            solver_message=reason,
        )
        self.last_info = info
        return next_state, info
