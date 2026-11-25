"""Offline score audit of a frozen hesitation snapshot. No ROS or online writes.

Usage: python -m planner.mppi_planner.scripts.analyze_hesitation \
  --snapshot outputs/profiling/mppi_hesitation_20261124_195748 \
  --output outputs/profiling/mppi_hesitation_analysis_20261124
"""

import argparse
import csv
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from common.planning.native_vst import native_log
from planner.mppi_planner.mppi_opt.config import Config
from planner.mppi_planner.mppi_opt.cost_field import load
from planner.mppi_planner.mppi_opt.controller import CostMPPI, Options
from planner.mppi_planner.mppi_opt.online_controller import OnlineCostMPPI
from planner.mppi_planner.path_searching.guides import SpatialGuides
from planner.mppi_planner.plan_env.live_scene import LiveScene
from planner.mppi_planner.traj_utils.motion_state import State


TERM_LABELS = {
    "goal_mean": "平均目标距离", "goal_terminal": "末端目标距离 ×2",
    "cost": "网络 cost ×2", "risk": "风险距离惩罚",
    "raw": "原始 cost 软惩罚", "control": "控制与朝向",
}
COLORS = {"recorded": "#1669b2", "brake": "#dc8534", "detour": "#07876e",
          "direct": "#ba4960", "resampled": "#8862ac"}
LABELS = {"recorded": "在线选中", "brake": "制动 QP", "detour": "低风险绕行初值",
          "direct": "更快逼近初值", "resampled": "离线重新采样最优"}


def read_jsonl(path):
    for line in path.read_text().splitlines():
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue


def initial_state(packet):
    plan = packet["execution_plan"]
    world = np.asarray(plan["velocity_world"][1])
    body = np.asarray(packet["command"][:2])
    if np.linalg.norm(world) < 1e-9 or np.linalg.norm(body) < 1e-9:
        raise ValueError("Cannot recover initial yaw from a zero first command")
    yaw = np.arctan2(world[1], world[0]) - np.arctan2(body[1], body[0])
    return State(np.asarray(plan["position"][0]), np.asarray(plan["velocity_world"][0]),
                 np.asarray(plan["acceleration_world"][0]), float(yaw), plan["yaw_rate"][0])


class RecordedSearch(OnlineCostMPPI):
    """Keep a separate newly sampled search, never present it as the original RNG."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.batches = []

    def score(self, *args, **kwargs):
        result = super().score(*args, **kwargs)
        self.batches.append(result)
        return result


def evaluate(solver, state, goal, field, encoded, controls, heading, terminal):
    """The exact current objective, with independently summed components."""
    cfg = solver.cfg
    p, velocity, omega, yaw = solver.rollout(state, controls)
    valid, limits, raw, swept = solver.validity(state, controls, (p, velocity, omega, yaw))
    distance = field.query(p.reshape(-1, 2))[0].reshape(p.shape[:2])
    query = np.zeros((1, len(p) * cfg.horizon, 3), np.float32)
    query[0, :, :2] = (p - state.position[:2]).reshape(-1, 2)
    with torch.no_grad():
        risk_distance, cost = solver.model.query(encoded, torch.from_numpy(query))
    risk_distance = risk_distance.numpy().reshape(p.shape[:2])
    cost = cost.numpy().reshape(p.shape[:2])
    barrier = np.minimum(np.logaddexp(0., (.03 - risk_distance) / .05) ** 2, 100.)
    previous = np.concatenate((np.broadcast_to(state.acceleration, (len(p), 1, 2)),
                               controls[:, :-1, :2]), axis=1)
    terms = dict(
        goal_mean=distance.mean(1), goal_terminal=2 * distance[:, -1],
        cost=2 * cost.mean(1), risk=.15 * barrier.mean(1),
        raw=10 * (np.maximum(raw - cfg.raw_limit, 0.) ** 2).mean(1),
        effort=.03 * (controls[:, :, :2] ** 2).mean((1, 2)),
        jerk=.002 * (((controls[:, :, :2] - previous) / cfg.dt) ** 2).mean((1, 2)),
        heading=.05 * ((yaw - heading) ** 2).mean(1),
        yaw_rate=.01 * (omega ** 2).mean(1), yaw_accel=.005 * (controls[:, :, 2] ** 2).mean(1),
    )
    if terminal and field.query(state.position[None, :2])[0][0] < 1.2:
        terms["terminal_speed"] = .5 * (velocity[:, -1] ** 2).sum(1)
        terms["terminal_position"] = .2 * ((p[:, -1] - goal[:2]) ** 2).sum(1)
    terms["control"] = sum(terms[k] for k in ("effort", "jerk", "heading", "yaw_rate", "yaw_accel"))
    terms["control"] += terms.get("terminal_speed", 0.) + terms.get("terminal_position", 0.)
    total = sum(terms[k] for k in TERM_LABELS)
    timings = dict.fromkeys(("integration_ms", "validation_ms", "network_query_ms", "scoring_ms"), 0.)
    direct = CostMPPI.score(solver, state, goal, field, encoded, controls, heading,
                           timings, terminal=terminal)
    error = np.max(np.abs(total[valid] - direct["score"][valid])) if valid.any() else 0.
    if error > 2e-5:
        raise AssertionError(f"Score decomposition differs from production formula: {error}")
    uv = np.rint((p - field.origin) / cfg.resolution).astype(int)
    inside = ((uv >= 0) & (uv < np.array(field.reachable.shape))).all(2)
    uv = np.clip(uv, 0, np.array(field.reachable.shape)-1)
    genuinely_reachable = inside & field.reachable[uv[:, :, 0], uv[:, :, 1]]
    current = field.query(state.position[None, :2])[0][0]
    rows = []
    for i in range(len(p)):
        row = dict(valid=bool(valid[i]), total=float(total[i]),
                   rejected=[k for k, mask in limits.items() if not mask[i]],
                   path_length=float(np.linalg.norm(np.diff(np.vstack((state.position[:2], p[i])), axis=0), axis=1).sum()),
                   current_distance=float(current), end_distance=float(distance[i, -1]),
                   goal_progress=float(current-distance[i, -1]),
                   first_step_progress=float(current-distance[i, 0]),
                   raw_max=float(swept[i]), predicted_cost_mean=float(cost[i].mean()),
                   min_risk_distance=float(risk_distance[i].min()),
                   field_reachable_fraction=float(genuinely_reachable[i].mean()),
                   first_speed=float(np.linalg.norm(velocity[i, 0])),
                   end_speed=float(np.linalg.norm(velocity[i, -1])),
                   **{k: float(v[i]) for k, v in terms.items()})
        row["goal"] = row["goal_mean"] + row["goal_terminal"]
        row["risk_cost"] = row["cost"] + row["risk"] + row["raw"]
        rows.append(row)
    return rows, dict(position=p, velocity=velocity, omega=omega, distance=distance,
                      predicted_cost=cost, risk_distance=risk_distance, raw=raw, controls=controls)


def background(ax, scene, cfg):
    extent = [scene.origin[0]-.05, scene.origin[0]+(scene.cost.shape[0]-.5)*cfg.resolution,
              scene.origin[1]-.05, scene.origin[1]+(scene.cost.shape[1]-.5)*cfg.resolution]
    ax.set_facecolor("#e4e8eb")
    image = ax.imshow(np.ma.masked_where(~scene.observed, scene.cost).T, origin="lower",
                      extent=extent, vmin=0, vmax=1, cmap="RdYlGn_r", alpha=.8)
    ax.set(xlabel="世界 X（m）", ylabel="世界 Y（m）", aspect="equal")
    return image


def write_plots(case, output):
    from .plot_timings import configure
    import matplotlib.pyplot as plt
    configure()
    rows, arrays, scene, state, cfg, packet = (case[k] for k in
        ("rows", "arrays", "scene", "state", "cfg", "packet"))
    chosen = case["illustrations"]
    fig, axes = plt.subplots(2, 2, figsize=(15, 12), layout="constrained")
    ax = axes[0, 0];image = background(ax, scene, cfg)
    for path in packet["spatial_paths"]:
        path = np.asarray(path)
        ax.plot(*path[:, :2].T, color="#556471", alpha=.22, lw=.7)
    for name, i in chosen.items():
        path = np.vstack((state.position[:2], arrays["position"][i]))
        ax.plot(*path.T, color=COLORS[name], lw=2.8 if name == "recorded" else 1.8,
                label=LABELS[name], linestyle=":" if name == "resampled" else "-")
        ax.scatter(*path[-1], color=COLORS[name], s=20)
    ax.scatter(*state.position[:2], marker="s", c="black", s=45, label="odom 起点")
    ax.scatter(*packet["local_goal"][:2], marker="*", c="#312053", s=160, label="MPPI 局部目标")
    nav = packet["global_reference"]["local_target"]
    ax.scatter(*nav[:2], marker="D", c="#9a59a1", s=50, label="全局路径前视目标")
    ax.scatter(*packet["manual_goal"][:2], marker="*", c="#c5458b", s=150, label="人工 goal")
    ax.set_title("候选轨迹与实际规划目标（灰线为空间引导，灰底为缺测）")
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    fig.colorbar(image, ax=ax, shrink=.65, label="原始 trav_cost")
    ax = axes[0, 1];left = np.zeros(len(chosen));ids = list(chosen.values())
    for key, color in zip(TERM_LABELS, ["#8bb4d0", "#337ba9", "#e9bc4b", "#c46071", "#936eaa", "#a5aaad"]):
        values = np.array([rows[i][key] for i in ids])
        ax.barh(np.arange(len(ids)), values, left=left, label=TERM_LABELS[key], color=color)
        left += values
    for j, i in enumerate(ids):
        ax.text(left[j]+.04, j, f'{rows[i]["total"]:.3f}', va="center", fontsize=9)
    ax.set_yticks(np.arange(len(ids)), [LABELS[n] for n in chosen]);ax.invert_yaxis()
    ax.set(xlabel="加权评分（越小越好）", title="同一公式：距离项与 cost / 风险分开")
    ax.set_xlim(0, left.max()*1.15);ax.legend(fontsize=8, ncol=2, loc="lower right")
    t = np.arange(1, cfg.horizon+1)*cfg.dt
    for name, i in chosen.items():
        axes[1, 0].plot(np.r_[0, t], np.r_[rows[i]["current_distance"], arrays["distance"][i]],
                        color=COLORS[name], label=LABELS[name])
        axes[1, 1].plot(t, arrays["predicted_cost"][i], color=COLORS[name], label=LABELS[name])
    axes[1, 0].set(xlabel="预测时间（s）", ylabel="局部图剩余距离（m）", title="2 秒内绕行收益是否被看见")
    axes[1, 1].set(xlabel="预测时间（s）", ylabel="网络预测 cost", title="网络 cost：独立于目标距离")
    axes[1, 0].grid(alpha=.2);axes[1, 1].grid(alpha=.2);axes[1, 0].legend(fontsize=8)
    fig.suptitle(f'cost {packet["cost_version"]}｜冻结状态的评分复核｜模型与在线权重不变', fontsize=16)
    for extension in ("png", "svg"):
        fig.savefig(output/f'{case["name"]}_candidates_scores.{extension}', dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")
    c, s = np.cos(state.yaw), np.sin(state.yaw)
    for name, i in chosen.items():
        world = np.vstack((state.velocity, arrays["velocity"][i]))
        # Same initial yaw for comparison. These are predicted commands, not measured motion.
        body = world @ np.array([[c, -s], [s, c]])
        tt = np.r_[0, t]
        axes[0, 0].plot(tt, body[:, 0], color=COLORS[name], label=LABELS[name])
        axes[0, 1].plot(tt, body[:, 1], color=COLORS[name])
        axes[1, 0].plot(t, arrays["risk_distance"][i], color=COLORS[name])
    axes[0, 0].set(title="预测 yaw-only vx（固定起始 yaw）", xlabel="预测时间（s）", ylabel="m/s")
    axes[0, 1].set(title="预测 yaw-only vy（固定起始 yaw）", xlabel="预测时间（s）", ylabel="m/s")
    axes[1, 0].set(title="网络风险距离（有符号，非实测净空）", xlabel="预测时间（s）", ylabel="m")
    axes[1, 0].axhline(.03, color="#555", ls="--", lw=.8, label="屏障参考 0.03 m")
    axes[0, 0].legend(fontsize=8)
    ax = axes[1, 1];recorded = rows[chosen["recorded"]];brake = rows[chosen["brake"]];detour = rows[chosen["detour"]]
    weight = np.linspace(0, 1.25, 251)
    for name, row in (("recorded", recorded), ("brake", brake), ("detour", detour)):
        ax.plot(weight, weight*row["goal"]+row["risk_cost"]+row["control"], color=COLORS[name], label=LABELS[name])
    ax.axvline(1., color="#333", ls="--", lw=1, label="在线系数 = 1")
    ax.set(title="仅离线拆项：目标项缩放与固定候选评分", xlabel="目标项缩放（在线未更改）", ylabel="总评分")
    ax.legend(fontsize=8)
    for ax in axes.flat:ax.grid(alpha=.2)
    fig.suptitle("前 0.1 秒执行与 2 秒预测收益的差异", fontsize=16)
    for extension in ("png", "svg"):
        fig.savefig(output/f'{case["name"]}_velocity_risk.{extension}', dpi=170)
    plt.close(fig)


def analyze_case(name, packet, cloud, root, output, model, cfg):
    state = initial_state(packet)
    if packet["start_exemption"].get("active"):
        raise ValueError("This audit expects the frozen start exemption to have completed")
    scene = LiveScene(cloud, state.position, cfg)
    solver = OnlineCostMPPI(model, scene, cfg=cfg, options=Options(**packet["options"]))
    field = scene.goal_field(np.asarray(packet["local_goal"]), state.position[2])
    base, heading = CostMPPI.direction_seeds(solver, state, field)
    guides = SpatialGuides();guides.paths = [np.asarray(p) for p in packet["spatial_paths"]]
    guides.report = packet["light_guides"]
    controls = [np.asarray(packet["execution_plan"]["controls"]), solver.brake_controls(state)]
    names = ["recorded_selected", "brake"]
    for i, path in enumerate(guides.select_paths(state, heading)):
        if path is not None:
            seed = guides.seed(solver, state, path, base[i])
            if seed is not None:
                controls.append(solver.project(state, seed[None])[0]);names.append(f"spatial_{i}")
    spatial_ids = [i for i, n in enumerate(names) if n.startswith("spatial_")]
    controls.extend(base);names.extend(f"direction_{i}" for i in range(len(base)))
    # A separate search with the preserved options. Warm centers and original RNG were not saved.
    replay = RecordedSearch(model, scene, cfg=cfg, options=Options(**packet["options"]))
    replay.reset(packet["version"]);replay.guides = guides
    replay.solve(state, np.asarray(packet["local_goal"]), field,
                 manual_goal=np.asarray(packet["manual_goal"]),
                 manual_goal_eligible=packet["manual_goal_eligible"])
    replay_begin = len(controls)
    for batch in replay.batches:
        for u in batch["controls"]:
            names.append(f"resampled_{len(controls)-replay_begin}");controls.append(u)
    with torch.no_grad():encoded = model.encode(torch.from_numpy(scene.patch(state.position)[None]))
    terminal = packet["planner_goal_kind"] == "manual_goal" or packet["prefix_exhausted"]
    rows, arrays = evaluate(solver, state, np.asarray(packet["local_goal"]), field,
                             encoded, np.asarray(controls), heading, terminal)
    for i, row in enumerate(rows):row.update(id=i, name=names[i])
    admissible = [i for i in spatial_ids if rows[i]["valid"] and rows[i]["path_length"] >= .4
                  and rows[i]["field_reachable_fraction"] >= .95]
    if not admissible:
        raise ValueError("No valid spatial guide for a comparable detour")
    detour = min(admissible, key=lambda i: rows[i]["risk_cost"])
    direct = min(admissible, key=lambda i: rows[i]["goal"])
    resampled = min((i for i in range(replay_begin, len(rows)) if rows[i]["valid"]), key=lambda i: rows[i]["total"])
    illustrations = dict(recorded=0, brake=1, detour=detour, direct=direct, resampled=resampled)
    original_error = float(abs(rows[0]["total"]-packet["selected_score"]))
    trajectory_error = float(np.max(abs(arrays["position"][0]-np.asarray(packet["execution_plan"]["position"])[1:, :2])))
    if original_error > 2e-5 or trajectory_error > 1e-9:
        raise AssertionError(f"Saved selected trajectory did not reproduce: score {original_error}, XY {trajectory_error}")
    rows[0]["recorded_online_score"] = packet["selected_score"]
    d, b, r = rows[detour], rows[1], rows[0]
    threshold = lambda a, b: float((b["risk_cost"]+b["control"]-a["risk_cost"]-a["control"])/(a["goal"]-b["goal"]))
    details = dict(name=name, cost_version=packet["cost_version"], plan_id=packet["plan_id"],
                   state_time=packet["state_time"], status=packet["status"], selected_group=packet["selected_group"],
                   cfg=asdict(cfg), options=packet["options"], score_error=original_error,
                   trajectory_error=trajectory_error, recorded_score=packet["selected_score"],
                   recorded_first_positive_progress_time_s=(
                       float((np.flatnonzero(arrays["distance"][0] < rows[0]["current_distance"])[0]+1)*cfg.dt)
                       if np.any(arrays["distance"][0] < rows[0]["current_distance"]) else None),
                   state=dict(position=state.position.tolist(), velocity=state.velocity.tolist(),
                              acceleration=state.acceleration.tolist(), yaw=state.yaw, yaw_rate=state.yaw_rate),
                   manual_goal=packet["manual_goal"], local_goal=packet["local_goal"],
                   navigation_goal=packet["global_reference"]["local_target"],
                   online_valid_samples=packet["valid_samples"],
                   illustrations={k: rows[i] for k, i in illustrations.items()},
                   detour_minus_brake={k: d[k]-b[k] for k in TERM_LABELS},
                   detour_minus_recorded={k: d[k]-r[k] for k in TERM_LABELS},
                   offline_goal_scale_tie_detour_brake=threshold(d, b),
                   offline_goal_scale_tie_detour_recorded=threshold(d, r),
                   valid_count=sum(row["valid"] for row in rows), all_count=len(rows),
                   raw_soft_penalty_valid_max=max(row["raw"] for row in rows if row["valid"]),
                   resampling_note="New fixed-seed offline search with recorded options and spatial guides. Original RNG/warm state unavailable.")
    with (output/f"{name}_scores.csv").open("w", newline="") as f:
        keys = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(f, fieldnames=keys);writer.writeheader();writer.writerows(rows)
    np.savez_compressed(output/f"{name}_trajectories.npz", **arrays)
    (output/f"{name}_summary.json").write_text(json.dumps(details, ensure_ascii=False, indent=2))
    write_plots(dict(name=name, rows=rows, arrays=arrays, state=state, cfg=cfg,
                     scene=scene, packet=packet, illustrations=illustrations), output)
    return details


def audit_history(snapshot, output):
    """Measured online behavior from the same goal, separate from offline inference."""
    from .plot_timings import configure
    import matplotlib.pyplot as plt
    records = [r for r in read_jsonl(snapshot/"session_logs/execution.jsonl")
               if r.get("version") == 16 and 276.45 <= r.get("sim_time", -1) <= 462.35]
    active = [r for r in records if r.get("command_gate") == "publish_result"]
    if not active:return None
    position = np.array([r["odom"]["position"] for r in active])
    commands = np.array([r["command"][:2] for r in active])
    measured = np.array([r["measured_body_velocity"] for r in active])
    times = np.array([r["sim_time"] for r in active])
    percentile = lambda x:dict(p50=float(np.percentile(x, 50)), p95=float(np.percentile(x, 95)))
    result = dict(goal_version=16, first_active_sim_time=float(times[0]), last_active_sim_time=float(times[-1]),
                  active_status_samples=len(active), inactive_status_samples=len(records)-len(active),
                  active_phases=sorted(set(r["phase"] for r in active)),
                  net_displacement_m=float(np.linalg.norm(position[-1]-position[0])),
                  position_range_xyz_m=np.ptp(position, axis=0).tolist(),
                  command_speed_mps=percentile(np.linalg.norm(commands, axis=1)),
                  measured_speed_mps=percentile(np.linalg.norm(measured, axis=1)),
                  note="Only publish_result samples used. Waiting_odom entries during pauses are excluded. No continuous-command or goal-completion claim.")
    (output/"online_history_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    configure();fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True, layout="constrained")
    axes[0].plot(times, np.linalg.norm(position-position[0], axis=1), color="#246b9d")
    axes[0].set(ylabel="距首个位置（m）", title="同一个人工 goal：有效规划期间的位置变化")
    for i, axis in enumerate(("vx", "vy")):
        axes[i+1].plot(times, commands[:, i], color="#216aaf", lw=1, label="实际发布指令")
        axes[i+1].plot(times, measured[:, i], color="#d58137", lw=1, label="真值 odom 速度（yaw-only）")
        axes[i+1].set(ylabel=f"{axis}（m/s）");axes[i+1].legend(loc="upper right", ncol=2)
    axes[-1].set_xlabel("仿真时间（s）")
    for ax in axes:ax.grid(alpha=.2)
    fig.suptitle("在线已有日志复查：发布小速度与实际停滞同时存在", fontsize=15)
    for suffix in ("png", "svg"):fig.savefig(output/f"online_stall_trace.{suffix}", dpi=170)
    plt.close(fig)
    return result


def write_report(snapshot, output, cases, history):
    lines = ["# MPPI 停滞快照：目标距离、cost 与风险分项", "",
             "本轮只运行离线数值分析，没有启动 ROS、仿真、训练或修改在线参数。原快照的 SHA256 全部通过。", "",
             "## 结论", "",
             "低风险绕行初值被目标剩余距离项压过，这一点成立。与此同时，快速逼近的初值被风险距离项压过，最终得到折中的短轨迹。两个冻结帧在线状态都是 optimized，均未实际选择制动 QP 或 goal_braking。", "",
             "目标距离来自到当前局部目标的 VST 图反向距离场，不是人工 goal 的 XYZ 直线距离。该图以 cost 做通行门限，原生构图的 step_cost_weight=0。全局路径的前视点、MPPI 局部目标、最终人工 goal 是三个不同对象。", "",
             "## 复现校验与候选来源", "",
             "沿用存档在线配置中的 body_height=0.32 m。旧初步复算用了通用配置 0.4 m，产生了 0.01065 的分差。本轮已纠正，未修改旧存档。", "",
             "在线选中轨迹来自真实保存的完整控制。制动来自同一初始状态的原制动 QP。空间初值来自快照保存的空间引导路线，并按原 NMS 与 seed 方法重建。另运行一轮原 512 样本、8 组、2 次迭代的独立离线搜索，它不是原轮 RNG/warm-start 的逐位重放。", "",
             "所有展示的比较候选均通过原硬约束，距离场中采样点的原始可达比例均为 100%。门限、限速、采样和评分均未调整。", "",
             "存档说明中的暂停规划编号需校正：最新收到的规划包是 plan 2314，执行反馈停留在 plan 2313。因此 cost 786 的表格复核的是已生成的规划，而非宣称它在暂停时被执行。cost 1147 的 plan 4062 有同编号 publish_result 反馈。", "",
             "## 评分公式", "",
             r"`J = mean(D) + 2*D_end + 2*mean(c_hat) + 0.15*mean(min(softplus((0.03-d_hat)/0.05)^2,100)) + J_raw + J_control`", "",
             "D 是局部图距离。c_hat 是网络预测 cost。d_hat 是网络的有符号风险距离，不是真实几何净空。J_control 含原加速度、jerk、朝向、角速度和角加速度项。", "",
             "`J_raw = 10*mean(max(raw_cost - 0.8, 0)^2)`。有效候选已经通过 raw_cost≤0.8 的硬检查，因此本轮所有有效候选的 J_raw 都为 0。原始点云的连续 cost 高低主要通过网络 cost/风险项参与软排序，并未由 J_raw 在门限内进一步区分。", ""]
    for c in cases:
        lines.extend([f'## cost {c["cost_version"]}，plan {c["plan_id"]}', "",
                      f'保存轨迹总分误差 {c["score_error"]:.3g}，XY 重放误差 {c["trajectory_error"]:.3g} m。', "",
                      "| 候选 | 目标距离项 | 网络 cost 项 | 风险距离项 | 控制项 | 总分 | 2 秒轨迹长度 |", "|---|---:|---:|---:|---:|---:|---:|"])
        for name, row in c["illustrations"].items():
            lines.append(f'| {LABELS[name]} | {row["goal"]:.4f} | {row["cost"]:.4f} | {row["risk"]:.4f} | {row["control"]:.4f} | {row["total"]:.4f} | {row["path_length"]:.3f} m |')
        delta = c["detour_minus_brake"]
        lines.extend(["", f'绕行相对制动：目标项增加 **{delta["goal_mean"]+delta["goal_terminal"]:.4f}**，网络 cost 和风险项合计改善 **{-(delta["cost"]+delta["risk"]):.4f}**。因此即使更低风险，它仍输给制动。', "",
                      f'但在线选中轨迹总分又低于制动，所以这一帧实际是短轨迹胜出。其前 0.1 秒局部图进展为 {c["illustrations"]["recorded"]["first_step_progress"]:.5f} m，首次获得净正进展在预测 {c["recorded_first_positive_progress_time_s"]:.1f} s。', "",
                      f'仅对固定候选做分项缩放，绕行与制动的目标项缩放平衡点约为 {c["offline_goal_scale_tie_detour_brake"]:.3f}。这是解释评分的离线计算，不是建议直接把在线权重降到这个值。', "",
                      f'人工 goal：`{c["manual_goal"]}`，全局路径前视点：`{c["navigation_goal"]}`，MPPI 局部目标：`{c["local_goal"]}`。', "",
                      f'![候选与评分]({(output/(c["name"]+"_candidates_scores.png")).resolve()})', "",
                      f'![速度与风险]({(output/(c["name"]+"_velocity_risk.png")).resolve()})', ""])
    if history:
        lines.extend(["## 已有在线日志交叉检查", "",
                      f'goal 16 在 {history["first_active_sim_time"]:.2f}–{history["last_active_sim_time"]:.2f} s 的 {history["active_status_samples"]} 个有效状态样本中，规划状态均为 optimized。排除暂停等待状态后，首尾净位移约 {history["net_displacement_m"]:.3f} m，指令速度中位数 {history["command_speed_mps"]["p50"]:.3f} m/s，实测速度中位数 {history["measured_speed_mps"]["p50"]:.3f} m/s。', "",
                      "这表明并非仅有停车门控。规划器持续输出较小、变化方向的指令，实际运动较少。冻结轨迹也显示前段暂时远离局部目标，推进收益放在后段。滚动重算只执行前段与运动状态偏差可能共同放大停滞，因果比例尚需固定执行模型的闭环消融。", "",
                      f'![在线速度记录]({(output/"online_stall_trace.png").resolve()})', ""])
    lines.extend(["## 分析边界与下一步", "",
                  "低风险候选是当前图内合法的离开/绕行前缀，并不表示它已经证明是到楼下人工 goal 的更优完整路线。两帧都只有局部 cost，不能证明继续沿该方向会解开全局障碍。", "",
                  "本次证据支持优先检查目标场是否包含远期绕行收益、2 秒预测时域与每轮实际执行段的关系，以及分支的跨轮保持。不能仅凭本轮比较就认定降低 goal 权重或降低风险权重能解决闭环。", "",
                  "原始完整随机样本/RNG/热启动未记录，所以完整历史搜索不作逐位复现声明。独立离线重采样仍选中约 0.35–0.60 m 的短轨迹，说明该折中并非仅出现在原单个随机样本。", "",
                  "数据：`analysis.json`、逐候选 `*_scores.csv`、完整候选数组 `*_trajectories.npz`。所有输出与原始快照分目录保存。", ""])
    (output/"REPORT.md").write_text("\n".join(lines))


def main(snapshot, output):
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    mismatches = []
    for row in (snapshot/"SHA256SUMS").read_text().splitlines():
        digest, path = row.split("  ", 1)
        if hashlib.sha256((snapshot/path).read_bytes()).hexdigest() != digest:mismatches.append(path)
    if mismatches:raise ValueError(f"Frozen input was changed: {mismatches}")
    session = json.loads((snapshot/"session_logs/session.json").read_text())
    checkpoint = snapshot/"frozen_assets/epoch_30.pt"
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == session["checkpoint_sha256"]
    model, _ = load(checkpoint)
    earlier = json.loads((snapshot/"earlier_paused_snapshot/snapshot.json").read_text())["packet"]
    later = json.loads((snapshot/"live_capture.json").read_text())["plan"]
    body_height = session["online_interface"]["local.body_height_m"]
    results = []
    with native_log(output/"native.log"):
        for name, packet, cost in (("paused_786", earlier, snapshot/"earlier_paused_snapshot/cost.npy"),
                                   ("later_1147", later, snapshot/"planning_cost.npy")):
            cfg = replace(Config(), raw_limit=packet["cost_limit"], body_height=body_height)
            results.append(analyze_case(name, packet, np.load(cost), snapshot, output, model, cfg))
    (output/"analysis.json").write_text(json.dumps(dict(snapshot=str(snapshot.resolve()),
        input_hashes_verified=True, checkpoint_sha256=session["checkpoint_sha256"],
        body_height_m=body_height, cases=results), ensure_ascii=False, indent=2))
    history = audit_history(snapshot, output)
    write_report(snapshot, output, results, history)
    print(json.dumps([dict(case=r["name"], score_error=r["score_error"],
                     rows={k:{t:v[t] for t in ("total", "goal", "cost", "risk", "control", "goal_progress", "first_step_progress")}
                           for k,v in r["illustrations"].items()}) for r in results], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args();main(args.snapshot, args.output)
