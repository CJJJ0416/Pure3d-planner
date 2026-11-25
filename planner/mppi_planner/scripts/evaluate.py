"""Sequential, equal-input numerical comparisons. No training or simulator.

Usage: python -m planner.mppi_planner.scripts.evaluate --output runs/planner/...
"""

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import torch

from planner.mppi_planner.mppi_opt.controller import CostMPPI, Options
from planner.mppi_planner.mppi_opt.config import Config, dump
from planner.mppi_planner.traj_utils.motion_state import State, arrival_ready
from planner.mppi_planner.traj_utils.planning_visualization import snapshot
from planner.mppi_planner.plan_env.fields import Scene
from planner.mppi_planner.mppi_opt.cost_field import load
from common.planning.native_search import native_log
from planner.mppi_planner.plan_manage.resources import (
    ROOT,
    FROZEN,
    CONTROLLER_SOURCE,
)

DATASET = ROOT / "outputs/planner/cost_mpc_3m_20261121/balanced_goal_dataset"


def digest(path):
    """计算文件 SHA256 摘要。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_cases(output, extra=10):
    """Use existing validation routes and genuinely blocked straight-line queries."""
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((DATASET / "manifest.json").read_text())
    parent = Path(manifest["parents"])
    episodes = [e for e in manifest["episodes"] if e["split"] == "validation"]
    cases = [
        dict(e, id=f"route_{i:02d}", map=str(parent / "validation_map.npz")) for i, e in enumerate(episodes)
    ]
    cases.append(
        dict(
            episodes[0],
            id="single_goal",
            goals=[episodes[0]["goals"][-1]],
            map=str(parent / "validation_map.npz"),
        )
    )
    if extra:
        with native_log(output / "query_native.log"):
            scene = Scene(FROZEN / "map.npz")
            rng = np.random.default_rng(821111)
            cells = np.argwhere(scene.cost <= 0.3)
            accepted = []
            attempts = 0
            while len(accepted) < extra and attempts < 2000:
                attempts += 1
                start, goal = scene.origin + cells[rng.choice(len(cells), 2, replace=False)] * 0.1
                euclidean = np.linalg.norm(goal - start)
                if not 2.0 <= euclidean <= 10.0:
                    continue
                line = start + np.linspace(0.0, 1.0, max(2, int(euclidean / 0.025)))[:, None] * (goal - start)
                if not (scene.raw(line) > 0.3).any():
                    continue
                goal = np.r_[goal, 0.45]
                start = np.r_[start, 0.45]
                if scene.native.match_body(start) is None or scene.native.match_body(goal) is None:
                    continue
                scene.cache.clear()
                field = scene.goal_field(goal, 0.45)
                cell = tuple(np.rint((start[:2] - scene.origin) / 0.1).astype(int))
                remaining = float(field.query([start[:2]])[0][0])
                if not field.reachable[cell] or not 4.0 <= remaining <= 12.0:
                    continue
                accepted.append(
                    dict(
                        id=f"detour_{len(accepted):02d}",
                        source="seeded_full_terrain_detour",
                        map=str(FROZEN / "map.npz"),
                        start=start.tolist(),
                        goals=[goal.tolist()],
                        vst_remaining_m=remaining,
                        straight_blocked=True,
                    )
                )
            if len(accepted) != extra:
                raise RuntimeError(
                    f"Only {len(accepted)}/{extra} connected detour cases after {attempts} attempts"
                )
        cases.extend(accepted)
    value = dict(
        seed=821111,
        cases=cases,
        model_sha256=digest(FROZEN / "epoch_30.pt"),
        maps={c["map"]: digest(Path(c["map"])) for c in cases},
    )
    dump(output / "cases.json", value)
    return value


def run_case(model, scene, episode, backend, output, render=True):
    """运行一个离线地图/条件/后端组合并收集指标。"""
    cfg = Config()
    options = Options(groups=1 if backend == "single_mppi" else 8)
    controller = CostMPPI(model, scene, options=options)
    state = State(np.asarray(episode["start"], dtype=float), np.zeros(2), np.zeros(2))
    goals = np.asarray(episode["goals"])
    arrays = dict(
        position=[state.position.copy()],
        velocity=[state.velocity.copy()],
        acceleration=[state.acceleration.copy()],
        command=[np.zeros(3)],
        time=[0.0],
        yaw=[0.0],
    )
    latencies, statuses, switches, modes, times_by_stage, changes = [], [], [], [], [], []
    goal_index, dwell, goal_steps = 0, 0, 0
    best_remaining, last_progress, violation = float("inf"), 0, 0
    reason = "goal_timeout"
    prepare_times = []
    began = perf_counter()
    field = None
    preview = []
    latest_candidates = []
    output.mkdir(parents=True, exist_ok=True)
    with (output / "steps.jsonl").open("w") as journal:
        for step in range(int(cfg.goal_timeout / cfg.dt) * len(goals)):
            goal = goals[goal_index]
            if goal_steps == 0:
                before = perf_counter()
                field = scene.goal_field(goal, state.position[2])
                prepare_times.append(1000 * (perf_counter() - before))
            previous = state
            state, info = controller.solve(state, goal, field)
            length = np.linalg.norm(state.position[:2] - previous.position[:2])
            sweep = previous.position[:2] + np.linspace(0.0, 1.0, max(2, int(np.ceil(length / 0.025)) + 1))[
                :, None
            ] * (state.position[:2] - previous.position[:2])
            unsafe = bool(scene.raw(sweep).max() > cfg.raw_limit + 1e-7)
            violation += int(unsafe)
            for name, value in (
                ("position", state.position.copy()),
                ("velocity", state.velocity.copy()),
                ("acceleration", state.acceleration.copy()),
                ("command", info["command"]),
                ("time", (step + 1) * cfg.dt),
                ("yaw", state.yaw),
            ):
                arrays[name].append(value)
            latencies.append(info["total_ms"])
            statuses.append(info["status"])
            mode = info.get("selected_group")
            if modes and mode is not None and modes[-1] is not None and mode != modes[-1]:
                changes.append(
                    dict(
                        sample=step + 1,
                        old_group=modes[-1],
                        new_group=mode,
                        velocity_before=previous.velocity.tolist(),
                        velocity_after=state.velocity.tolist(),
                        acceleration_before=previous.acceleration.tolist(),
                        acceleration_after=state.acceleration.tolist(),
                        jerk=((state.acceleration - previous.acceleration) / cfg.dt).tolist(),
                    )
                )
            modes.append(mode)
            times_by_stage.append(info.get("timings", {}))
            if step % 20 == 0 and info.get("candidates"):
                preview.append(dict(sample=step + 1, candidates=info["candidates"]))
            latest_candidates = info.get("candidates", [])
            journal.write(
                json.dumps(
                    dict(
                        step=step + 1,
                        goal=goal_index,
                        position=state.position.tolist(),
                        velocity=state.velocity.tolist(),
                        command=np.asarray(info["command"]).tolist(),
                        status=info["status"],
                        total_ms=info["total_ms"],
                        timings=info.get("timings"),
                        selected_group=mode,
                        selected_score=info.get("selected_score"),
                        valid_samples=info.get("valid_samples"),
                        rejected=info.get("rejected"),
                    ),
                    allow_nan=False,
                )
                + "\n"
            )
            goal_steps += 1
            if render and (step + 1) % 50 == 0:
                progress = output / "progress" / f"step_{step + 1:05d}.png"
                snapshot(
                    scene,
                    model,
                    episode,
                    dict(**arrays, switches=switches),
                    latest_candidates,
                    progress,
                    f'{backend} | {episode["id"]} | {len(switches)}/{len(goals)} reached | {info["status"]}',
                )
                shutil.copy2(progress, output / "latest_progress.png")
            if info["remaining"] < best_remaining - 0.02:
                best_remaining = info["remaining"]
                last_progress = goal_steps
            ready = arrival_ready(
                state,
                goal,
                info["status"],
                cfg,
                cfg.arrival_speed_tolerance,
                final=goal_index == len(goals) - 1,
            )
            dwell = dwell + 1 if ready else 0
            if unsafe or info["status"] == "braking_infeasible":
                reason = "raw_cost_violation" if unsafe else "infeasible_control"
                break
            if dwell >= round(cfg.dwell / cfg.dt):
                switches.append(
                    dict(
                        goal=goal_index,
                        sample=step + 1,
                        position_error=float(np.linalg.norm(state.position[:2] - goal[:2])),
                        absolute_speed=float(np.linalg.norm(state.velocity)),
                        yaw_rate=float(state.yaw_rate),
                    )
                )
                goal_index += 1
                dwell = 0
                goal_steps = 0
                controller.previous = None
                best_remaining, last_progress = float("inf"), 0
                if goal_index == len(goals):
                    reason = "all_goals_stopped"
                    break
            if goal_steps - last_progress >= 80:
                reason = "no_goal_progress"
                break
            if goal_steps >= int(cfg.goal_timeout / cfg.dt):
                break
    arrays = {key: np.asarray(value) for key, value in arrays.items()}
    jerk = np.diff(arrays["acceleration"], axis=0) / cfg.dt
    command_jerk = np.diff(arrays["command"][:, :2], n=2, axis=0) / cfg.dt**2
    raw = scene.raw(arrays["position"][:, :2])
    report = dict(
        id=episode["id"],
        backend=backend,
        source=episode["source"],
        reached=len(switches),
        goals=len(goals),
        reason=reason,
        stops=switches,
        raw_cost_violations=violation,
        max_speed=float(np.linalg.norm(arrays["velocity"], axis=1).max()),
        max_acceleration=float(np.linalg.norm(arrays["acceleration"], axis=1).max()),
        max_jerk=float(np.linalg.norm(jerk, axis=1).max()),
        max_yaw_rate=float(np.abs(arrays["command"][:, 2]).max()),
        max_yaw_acceleration=float(np.abs(np.diff(arrays["command"][:, 2]) / cfg.dt).max()),
        command_jerk_p95=(
            float(np.percentile(np.linalg.norm(command_jerk, axis=1), 95)) if len(command_jerk) else 0.0
        ),
        raw_cost_integral=float(np.trapz(raw, dx=cfg.dt)),
        simulated_seconds=float(arrays["time"][-1]),
        path_length=float(np.linalg.norm(np.diff(arrays["position"], axis=0), axis=1).sum()),
        solve_ms=dict(
            p50=float(np.median(latencies)),
            p95=float(np.percentile(latencies, 95)),
            cold_first=float(latencies[0]),
            maximum=float(max(latencies)),
        ),
        prepare_ms=prepare_times,
        statuses=dict(Counter(statuses)),
        switches=changes,
        wall_seconds=perf_counter() - began,
        stage_ms={
            key: dict(
                p50=float(np.median([r.get(key, 0.0) for r in times_by_stage])),
                p95=float(np.percentile([r.get(key, 0.0) for r in times_by_stage], 95)),
            )
            for key in sorted({k for row in times_by_stage for k in row})
        },
    )
    report["controller_sha256"] = digest(
        CONTROLLER_SOURCE
    )
    report["model_sha256"] = digest(FROZEN / "epoch_30.pt")
    report["map_sha256"] = digest(Path(episode["map"]))
    report["options"] = asdict(options)
    np.savez_compressed(
        output / "trajectory.npz",
        **arrays,
        goals=goals,
        latency_ms=np.asarray(latencies),
        status=np.asarray(statuses),
    )
    dump(output / "report.json", report)
    dump(output / "candidates.json", preview)
    if render:
        snapshot(
            scene,
            model,
            episode,
            dict(**arrays, switches=switches),
            latest_candidates,
            output / "trajectory.png",
            f'{backend} | {episode["id"]} | {len(switches)}/{len(goals)} reached | {reason}',
        )
    return report


def run(args):
    """执行完整离线评估矩阵并写报告。"""
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    cases_path = args.cases or args.output / "cases.json"
    cases = (
        json.loads(cases_path.read_text()) if cases_path.exists() else prepare_cases(args.output, args.extra)
    )
    if cases["model_sha256"] != digest(FROZEN / "epoch_30.pt"):
        raise ValueError("Case manifest uses a different model")
    for path, expected in cases["maps"].items():
        if digest(Path(path)) != expected:
            raise ValueError("Changed map: " + path)
    selected = [c for c in cases["cases"] if not args.only or c["id"] in args.only]
    model, _ = load(FROZEN / "epoch_30.pt")
    summary = dict(
        config=asdict(Config()),
        options=asdict(Options()),
        cases=str(cases_path),
        model_sha256=cases["model_sha256"],
        mode="fixed Z numerical, no training, no simulator",
        rows=[],
    )
    for backend in args.backends:
        scene = None
        last_map = None
        for episode in selected:
            destination = args.output / backend / episode["id"]
            existing = destination / "report.json"
            if args.resume and existing.exists():
                prior = json.loads(existing.read_text())
                source = CONTROLLER_SOURCE
                if (
                    prior.get("controller_sha256") == digest(source)
                    and prior.get("model_sha256") == cases["model_sha256"]
                    and prior.get("map_sha256") == cases["maps"][episode["map"]]
                ):
                    summary["rows"].append(prior)
                    continue
            if last_map != episode["map"]:
                with native_log(args.output / f'{backend}_{episode["id"]}_native.log'):
                    scene = Scene(Path(episode["map"]))
                last_map = episode["map"]
            print(f'{backend} {episode["id"]} starting', flush=True)
            row = run_case(model, scene, episode, backend, destination, not args.no_render)
            summary["rows"].append(row)
            dump(args.output / "summary.json", summary)
            print(
                f'{backend} {episode["id"]}: {row["reached"]}/{row["goals"]}, {row["reason"]}, P95={row["solve_ms"]["p95"]:.1f}ms',
                flush=True,
            )
    summary["complete"] = len(summary["rows"]) == len(selected) * len(args.backends)
    dump(args.output / "summary.json", summary)
    return summary


def main():
    """命令行入口：解析评估参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=Path)
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=["single_mppi", "grouped_mppi"],
        default=["single_mppi", "grouped_mppi"],
    )
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--extra", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
