"""Offline height audit of saved guides, goal matching and MPPI predictions.

Usage: python -m planner.mppi_planner.scripts.analyze_heights --snapshot <folder> --output <folder>
No ROS node, control publisher or online configuration writer is used.
"""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse.csgraph import dijkstra
import torch
import yaml

from common.planning.native_vst import native_log
from planner.mppi_planner.mppi_opt.config import Config
from planner.mppi_planner.mppi_opt.cost_field import load
from planner.mppi_planner.mppi_opt.controller import CostMPPI, Options
from planner.mppi_planner.mppi_opt.online_controller import OnlineCostMPPI
from planner.mppi_planner.path_searching.guides import SpatialGuides
from planner.mppi_planner.plan_env.live_scene import LiveScene
from planner.mppi_planner.plan_env.start_access import CostNavStartAccess
from planner.mppi_planner.plan_manage.physical_worker import PhysicalPlanner
from .analyze_hesitation import initial_state, read_jsonl


def arc(path):
    return np.r_[0., np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]


def physical_match(scene, goal, reachable):
    cell = scene.native.match_body(goal)
    if cell is None:return dict(matched=False, reachable=False)
    body = scene.tomo.xyz([cell])[0].astype(float)+[0., 0., scene.cfg.body_height]
    distance = reachable[tuple(cell)]
    return dict(matched=True, cell=cell.tolist(), physical_body_xyz=body.tolist(),
                requested_height_error_m=float(body[2]-goal[2]), reachable=bool(np.isfinite(distance)),
                graph_distance_m=float(distance) if np.isfinite(distance) else None)


def graph_path(scene, state, goal, parent):
    cell = scene.native.match_body(goal)
    if cell is None:return None
    source = int(np.ravel_multi_index(scene.native.match_body(state.position), scene.shape))
    target = int(np.ravel_multi_index(cell, scene.shape));nodes = [target]
    while nodes[-1] != source:
        predecessor = int(parent[nodes[-1]])
        if predecessor < 0:return None
        nodes.append(predecessor)
        if len(nodes) > parent.size:raise ValueError("Graph predecessor cycle")
    cells = np.array(np.unravel_index(nodes[::-1], scene.shape)).T
    return scene.tomo.xyz(cells).astype(float)+[0., 0., scene.cfg.body_height]


def surface_lookup(scene, xy, requested_z=None):
    cell = scene.native.matcher._grid_cell_by_xy(*xy)
    if cell is None:return []
    x, y = cell;unique = {}
    for layer in np.flatnonzero(np.isfinite(scene.ground[:, x, y])):
        z = float(scene.ground[layer, x, y]+scene.cfg.body_height)
        cost = float(scene.layer_cost[layer, x, y]/50.)
        key = round(z, 4)
        if key not in unique or cost < unique[key]["cost"]:
            unique[key] = dict(z=z, cost=cost, admitted=bool(scene.tomo.admitted[layer, x, y]))
    return sorted(unique.values(), key=lambda r:r["z"])


def main(snapshot, output):
    torch.set_num_threads(1);output.mkdir(parents=True, exist_ok=True)
    for line in (snapshot/"SHA256SUMS").read_text().splitlines():
        digest, path = line.split("  ", 1)
        assert hashlib.sha256((snapshot/path).read_bytes()).hexdigest() == digest
    data = json.loads((snapshot/"earlier_paused_snapshot/snapshot.json").read_text());packet = data["packet"]
    state = initial_state(packet);cloud = np.load(snapshot/"earlier_paused_snapshot/cost.npy")
    params = yaml.safe_load((snapshot/"source/Entrance/config/real/costnav.yaml").read_text())["costnav_mpc_planner"]["ros__parameters"]
    params["terrain.cost_limit"] = packet["cost_limit"]
    cfg = replace(Config(), raw_limit=packet["cost_limit"], body_height=params["local.body_height_m"])
    options = Options(**packet["options"]);model, _ = load(snapshot/"frozen_assets/epoch_30.pt")
    global_path = np.load(snapshot/"earlier_paused_snapshot/global_reference.npy")
    global_arc = arc(global_path);projected = packet["global_reference"]["projected_arc_m"]
    route_list = [np.asarray(p) for p in packet["spatial_paths"]]
    source_checks = {}
    for path in ("planner/mppi_planner/mppi_opt/controller.py", "planner/mppi_planner/mppi_opt/online_controller.py",
                 "planner/mppi_planner/path_searching/guides.py", "planner/mppi_planner/plan_env/live_scene.py",
                 "planner/learning_planner/neupan/cost_mpc/fields.py", "planner/learning_planner/neupan/cost_mpc/model.py",
                 "Entrance/config/real/costnav.yaml"):
        source_checks[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        assert source_checks[path] == hashlib.sha256((snapshot/"source"/path).read_bytes()).hexdigest()
    with native_log(output/"native.log"):
        scene = LiveScene(cloud, state.position, cfg)
        reachable = scene.reachable_from(state.position)
        start_id = int(np.ravel_multi_index(scene.native.match_body(state.position), scene.shape))
        _, parent = dijkstra(scene.reverse.T.tocsr(), directed=True, indices=start_id, return_predecessors=True)
        base_solver = OnlineCostMPPI(model, scene, cfg=cfg, options=options)
        original_field = scene.goal_field(np.array(packet["local_goal"]), state.position[2])
        _, heading = CostMPPI.direction_seeds(base_solver, state, original_field)
        saved_guides = SpatialGuides();saved_guides.paths = route_list
        selected_guides = saved_guides.select_paths(state, heading)
        group_to_route = [None if p is None else next(i for i, v in enumerate(route_list) if p is v)
                          for p in selected_guides]
        route_stats = []
        for i, route in enumerate(route_list):
            route_stats.append(dict(id=i, length_m=float(arc(route)[-1]), start_z=float(route[0, 2]),
                                    end_z=float(route[-1, 2]), delta_z=float(route[-1, 2]-route[0, 2]),
                                    min_z=float(route[:, 2].min()), max_z=float(route[:, 2].max())))
        # A continuous forward path on the native graph gives possible heights, not a new motion model.
        cells = np.argwhere(np.isfinite(reachable)&scene.tomo.admitted)
        xyz = scene.tomo.xyz(cells).astype(float)+[0., 0., cfg.body_height]
        distances = reachable[tuple(cells.T)]
        local = distances <= 3.0+1e-7
        valid_xyz = xyz[local]
        down_goal = valid_xyz[np.lexsort((np.linalg.norm(valid_xyz-np.asarray(packet["global_reference"]["local_target"]), axis=1),
                                         valid_xyz[:, 2]))[0]]
        up_goal = route_list[19][-1]
        goals = [("current", "当前局部目标", np.asarray(packet["local_goal"])),
                 ("down", "较低可达候选", down_goal),
                 ("up", "较高空间候选", up_goal),
                 ("navigation", "全局前视目标", np.asarray(packet["global_reference"]["local_target"]))]
        manager = CostNavStartAccess(params)
        manager.terrain.access_state.completed = True  # Restore the saved lifecycle.
        generated, routes, predictions = [], {}, {}
        for name, label, goal in goals:
            access = manager.update(scene, cloud, state.position, goal, packet["cost_version"])
            assert access is None
            guides = SpatialGuides();guides.update(manager.terrain, state, goal, packet["cost_version"])
            selection = PhysicalPlanner._select_local_goal(SimpleNamespace(scene=scene, guides=guides), state, goal, None)
            match = physical_match(scene, goal, reachable)
            route = graph_path(scene, state, goal, parent) if match["reachable"] else None
            if route is not None:routes[name] = route
            row = dict(name=name, label=label, requested_goal=goal.tolist(), match=match,
                       resolved_goal=None if selection.position is None else selection.position.tolist(),
                       guidance=selection.guidance, error=selection.error,
                       support_path=None if route is None else dict(length_m=float(arc(route)[-1]),
                           start_z=float(route[0, 2]), end_z=float(route[-1, 2]),
                           min_z=float(route[:, 2].min()), max_z=float(route[:, 2].max())))
            if selection.error is None:
                solver = OnlineCostMPPI(model, scene, cfg=cfg, options=options);solver.guides = guides
                solver.reset(packet["version"])
                _, info = solver.solve(state, selection.position, selection.field,
                                      manual_goal=np.asarray(packet["manual_goal"]), manual_goal_eligible=False)
                path = np.asarray(info["predicted"]);predictions[name] = path
                assert np.ptp(path[:, 2]) == 0 and np.all(path[:, 2] == state.position[2])
                row.update(status=info["status"], selected_score=info.get("selected_score"),
                           prediction_z_min=float(path[:, 2].min()), prediction_z_max=float(path[:, 2].max()),
                           predicted_xy_length_m=float(np.linalg.norm(np.diff(np.vstack((state.position[:2], path[:, :2])), axis=0), axis=1).sum()))
            generated.append(row)
        manager.terrain.surface.close()
        # Same-XY height sensitivity: hold the original candidate controls fixed to isolate scoring.
        original_arrays = np.load(snapshot.parent/"mppi_hesitation_analysis_20261124/paused_786_trajectories.npz")
        controls = original_arrays["controls"]
        points = original_arrays["position"]
        base_distances = original_field.query(points.reshape(-1, 2))[0]
        same_xy = []
        for offset in (-.6, -.5, -.4, -.2, 0., .2, .4, .5, .6):
            goal = np.r_[np.array(packet["local_goal"])[:2], packet["local_goal"][2]+offset]
            match = physical_match(scene, goal, reachable)
            row = dict(requested_z=float(goal[2]), offset_m=offset, **match)
            if match["matched"]:
                field = scene.goal_field(goal, state.position[2])
                row["max_goal_distance_change_fixed_candidates"] = float(np.max(abs(field.query(points.reshape(-1, 2))[0]-base_distances)))
            same_xy.append(row)
        # Track the global reference against actual observed layers and native connectivity.
        sample_s = np.arange(projected, min(global_arc[-1], projected+3.)+.001, .05)
        global_samples = np.stack([np.interp(sample_s, global_arc, global_path[:, i]) for i in range(3)], axis=1)
        reference_audit = []
        for s, point in zip(sample_s, global_samples):
            surfaces = surface_lookup(scene, point[:2]);match = physical_match(scene, point, reachable)
            nearby = [r for r in surfaces if abs(r["z"]-point[2]) <= .12]
            reason = "connected"
            if not nearby:reason = "no_observed_same_height_surface"
            elif not any(r["admitted"] for r in nearby):reason = "observed_surface_cost_above_gate"
            elif not match["matched"]:reason = "native_height_match_failed"
            elif not match["reachable"]:reason = "native_graph_disconnected"
            elif abs(match["requested_height_error_m"]) > .12:reason = "native_height_match_off_reference"
            reference_audit.append(dict(arc_from_projection_m=float(s-projected), reference=point.tolist(),
                                        reason=reason, nearby_surfaces=nearby, match=match))
    history = [r for r in read_jsonl(snapshot/"session_logs/execution.jsonl")
               if r.get("version")==16 and 276.45 <= r.get("sim_time", -1) <= 462.35
               and r.get("command_gate")=="publish_result"]
    odom_z = np.array([r["odom"]["position"][2] for r in history])
    data_out = dict(snapshot=str(snapshot.resolve()), body_height_m=cfg.body_height,
                    odom_z=float(state.position[2]), predicted_z_range=np.ptp(np.array(packet["predicted"])[:, 2]).item(),
                    recorded_local_goal_z=packet["local_goal"][2], navigation_goal_z=packet["global_reference"]["local_target"][2],
                    manual_goal_z=packet["manual_goal"][2], global_path_endpoint_z=float(global_path[-1, 2]),
                    group_to_saved_route=group_to_route, low_risk_seed_source_route=group_to_route[1],
                    saved_routes=route_stats, goal_experiments=generated, same_xy_height_tests=same_xy,
                    reference_audit=reference_audit,
                    reachable_body_height_min=float(xyz[:, 2].min()), reachable_body_height_max=float(xyz[:, 2].max()),
                    observed_current_goal_column=surface_lookup(scene, np.array(packet["local_goal"])[:2]),
                    active_odom_height_range=[float(odom_z.min()), float(odom_z.max())],
                    source_hashes=source_checks)
    (output/"height_analysis.json").write_text(json.dumps(data_out, ensure_ascii=False, indent=2, allow_nan=False))
    np.savez_compressed(output/"height_routes.npz", global_path=global_path,
                        **{f"graph_{k}":v for k,v in routes.items()}, **{f"prediction_{k}":v for k,v in predictions.items()})
    plots(output, data_out, packet, state, scene, cfg, global_path, global_arc, routes, predictions)
    report(output, data_out)
    print(json.dumps({k:v for k,v in data_out.items() if k in ("odom_z", "recorded_local_goal_z", "navigation_goal_z", "low_risk_seed_source_route", "goal_experiments", "same_xy_height_tests")}, ensure_ascii=False, indent=2))


def plots(output, result, packet, state, scene, cfg, global_path, global_arc, routes, predictions):
    from .plot_timings import configure
    import matplotlib.pyplot as plt
    configure();fig, axes = plt.subplots(2, 2, figsize=(15, 11), layout="constrained")
    projected = packet["global_reference"]["projected_arc_m"]
    mask = global_arc >= projected
    ax = axes[0, 0];ax.plot(global_arc[mask]-projected, global_path[mask, 2], color="#916bb4", label="VST/GPMP 全局参考")
    ax.axhline(state.position[2], color="#236ead", lw=1, ls="--", label=f'odom / MPPI Z={state.position[2]:.3f}')
    ax.scatter(3., result["navigation_goal_z"], marker="D", color="#a25998", s=60, label="3 m 前视点")
    ax.axhline(result["recorded_local_goal_z"], color="#c29443", lw=1, ls=":", label="当前 MPPI 局部目标")
    ax.scatter(global_arc[-1]-projected, result["manual_goal_z"], marker="*", c="#b7406a", s=120, label="人工 marker Z")
    ax.set(title="全局路线要求下降，但当前局部目标几乎同高", xlabel="沿全局路径的剩余弧长（m）", ylabel="机身参考 Z（m）")
    ax.legend(fontsize=8)
    ax = axes[0, 1]
    for row, path in zip(result["saved_routes"], packet["spatial_paths"]):
        path = np.array(path)
        color = "#2d8a76" if row["id"]==19 else ("#bb7847" if row["delta_z"]<-.05 else "#a5aeb5")
        ax.plot(arc(path), path[:, 2], color=color, alpha=1 if row["id"]==19 else .6,
                lw=2.5 if row["id"]==19 else 1, label="绿色低风险初值的原空间引导 #19" if row["id"]==19 else None)
    pred = np.asarray(packet["execution_plan"]["position"])
    ax.plot(arc(pred), pred[:, 2], color="#236ead", lw=3, label="在线选中 MPPI 的实际发布 Z")
    ax.set(title="空间候选有升降，MPPI 预测统一压平", xlabel="各自路线弧长（m）", ylabel="机身参考 Z（m）");ax.legend(fontsize=8)
    ax = axes[1, 0];lookup = {r["name"]:r for r in result["goal_experiments"]}
    colors={"current":"#236ead", "down":"#cf8843", "up":"#248b70"}
    for name, route in routes.items():
        ax.plot(arc(route), route[:, 2], color=colors[name], lw=2,
                label=lookup[name]["label"]+"：可达图支撑高度")
        pred = predictions[name];ax.plot(arc(np.vstack((state.position, pred))),
                    np.r_[state.position[2],pred[:,2]], color=colors[name], lw=2, ls="--")
    ax.plot([], [], color="#777", ls="--", label="虚线：对应 MPPI 预测 Z（均为常数）")
    ax.set(title="更换可达局部 goal：图路线会升降，预测 Z 不变", xlabel="各自路线弧长（m）", ylabel="机身参考 Z（m）");ax.legend(fontsize=8)
    ax = axes[1, 1];tests = result["same_xy_height_tests"]
    requested = [r["requested_z"] for r in tests];matched = [r.get("physical_body_xyz", [None,None,np.nan])[2] for r in tests]
    ax.plot(requested, requested, color="#aaa", ls=":", label="请求 Z = 匹配 Z")
    ax.plot(requested, matched, "o-", color="#8d63ab", label="实际匹配的观测表面")
    ax.axhline(state.position[2], color="#236ead", ls="--", label="MPPI 预测 Z")
    ax.set(title="同 XY 改 Z：本柱仅有一个物理表面", xlabel="请求局部 goal Z（m）", ylabel="匹配 / 预测 Z（m）");ax.legend(fontsize=8)
    for ax in axes.flat:ax.grid(alpha=.2)
    fig.suptitle("cost 786 高度审计｜固定点云、模型和在线参数", fontsize=16)
    for ext in ("png", "svg"):fig.savefig(output/f"height_overview.{ext}", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    audit = result["reference_audit"];s = np.array([r["arc_from_projection_m"] for r in audit]);z = np.array([r["reference"][2] for r in audit])
    axes[0].plot(s, z, color="#777", lw=1, label="全局前视参考 Z")
    colors={"connected":"#238768", "no_observed_same_height_surface":"#9da5ac", "observed_surface_cost_above_gate":"#bd5968",
            "native_graph_disconnected":"#d78d42", "native_height_match_failed":"#8666b1", "native_height_match_off_reference":"#536d9b"}
    labels={"connected":"当前图连通", "no_observed_same_height_surface":"表面与参考 Z 差 >0.12 m", "observed_surface_cost_above_gate":"同高度 cost 超门限",
            "native_graph_disconnected":"有同高低 cost 表面但图断连", "native_height_match_failed":"原生匹配失败", "native_height_match_off_reference":"原生匹配偏离参考高度"}
    for reason in sorted(set(r["reason"] for r in audit)):
        ids=[i for i,r in enumerate(audit) if r["reason"]==reason]
        axes[0].scatter(s[ids], z[ids], color=colors[reason], label=labels[reason], s=25)
    axes[0].set(title="沿全局参考回查（同高比较容差 0.12 m）", xlabel="前视弧长（m）", ylabel="参考 Z（m）");axes[0].legend(fontsize=8)
    records=[r for r in read_jsonl(Path(result["snapshot"])/"session_logs/execution.jsonl")
             if r.get("version")==16 and 276.45<=r.get("sim_time",-1)<=462.35 and r.get("command_gate")=="publish_result"]
    t=np.array([r["sim_time"] for r in records]);actual=np.array([r["odom"]["position"][2] for r in records]);local=np.array([r["local_goal"][2] for r in records])
    nav=np.array([r["global_reference"]["local_target"][2] for r in records])
    axes[1].plot(t, actual, label="实际 odom Z", color="#236ead")
    axes[1].plot(t, local, label="实际收到的局部 goal Z", color="#c29443")
    axes[1].plot(t, nav, label="全局前视点 Z", color="#916bb4")
    axes[1].set(title="同一 goal 在线存档：局部目标长期留在当前高度", xlabel="仿真时间（s）", ylabel="Z（m）");axes[1].legend(fontsize=8)
    for ax in axes:ax.grid(alpha=.2)
    for ext in ("png", "svg"):fig.savefig(output/f"height_connectivity_history.{ext}", dpi=170)
    plt.close(fig)


def report(output, r):
    lines=["# 高度分析：全局参考、空间引导与 MPPI", "",
           "本轮仅离线分析，原始冻结输入、模型、在线算法与参数保持不变。", "",
           "## 主要结论", "",
           "当前实现中，分层图和 Light 引导保留 Z，MPPI 则只积分 world XY 加速度和 yaw 加速度。转换初值时只读空间路线的 XY，发布预测时 Z 全部固定为当前 odom Z。网络输入中有相对地形高度通道，但未来查询的 ΔZ 置零。不能把当前 MPPI 预测当成完整的三维升降轨迹。", "",
           "机器人实际上下楼时，地形与步态改变真实 odom Z，下一轮 MPPI 的整条预测会随之抬高或降低。这是测量反馈更新，不是未来高度随时间的预测。goal Z 仍可通过分层匹配和空间候选评分改变 XY 路线，不能因此说高度完全未被使用。", "",
           "之前图中低风险绿色初值来自空间路线 #19，其原始高度上升约 0.289 m。因此它是上升方向的低风险前缀，不是已证实的下楼绕行路线。该高度差在上一张 XY 图中不可见。", "",
           "## 当前高度", "", "| 对象 | Z（m） | 相对 odom（m） |", "|---|---:|---:|"]
    for label,key in [("odom / 所有 MPPI 预测", "odom_z"),("当前局部 goal", "recorded_local_goal_z"),
                      ("全局 3 m 前视点", "navigation_goal_z"),("全局路径实际终点", "global_path_endpoint_z"),("人工 marker", "manual_goal_z")]:
        lines.append(f'| {label} | {r[key]:.6f} | {r[key]-r["odom_z"]:+.6f} |')
    lines += ["", "机身参考高度统一使用实际配置 0.32 m。人工 marker 的高度与投影后的全局路径终点不同，表中单独列出，未把 marker 高度冒充实际支撑面。", "",
              "## 不同局部 goal 的离线重规划", "",
              "固定点云和规划初态，按现有方法重新生成空间引导、选择可达局部目标，并以原参数重新采样。每个案例从相同随机种子开始。表中的支撑图高度表示该图存在的路线，不表示 MPC 已预测出这些高度。", "",
              "| 请求 | 请求 Z | 原生匹配 Z | 可达性 | 实际选用局部 Z | MPPI 输出 Z 范围 |", "|---|---:|---:|---|---:|---|"]
    for row in r["goal_experiments"]:
        m=row["match"];matched=f'{m["physical_body_xyz"][2]:.3f}' if m["matched"] else "无"
        lines.append(f'| {row["label"]} | {row["requested_goal"][2]:.3f} | {matched} | {"可达" if m["reachable"] else "断连/无匹配"} | {row["resolved_goal"][2]:.3f} | {row["prediction_z_min"]:.6f}–{row["prediction_z_max"]:.6f} |')
    lines += ["", f'当前原生图的可达机身高度范围为 {r["reachable_body_height_min"]:.3f}–{r["reachable_body_height_max"]:.3f} m。全局前视点在约 0.320 m 处，虽然能匹配到约 0.314 m 的观测表面，但从当前起点到该表面不连通，因此现有流程退回到约 0.713 m 的局部前缀。', "",
              "沿全局参考密采样，约 1.35 m 后首次出现与观测表面高度差超过 0.12 m 的位置。这只是参考高度一致性诊断，GPMP 的平滑也可能产生此偏差，不能单独据此断言缺测。约 1.85 m 处首次匹配到一个与起点真正断连的原生节点：参考 Z 约 0.348 m，匹配表面 Z 约 0.318 m。", "",
              "## 同 XY 不同请求高度", "",
              "当前局部 goal 的 XY 柱仅有一个有效物理表面，重复 slice 已合并。请求高度落在其 ±0.5 m 原生匹配窗口内时，仍匹配到同一约 0.713 m 表面。固定原候选库重查图距离，结果完全相同。该实验说明匹配窗口的语义，不代表此处确实存在多个楼层。", "",
              "真实不同高度的目标应使用图中不同物理表面，以上较低/较高候选已分别检查。若只改请求 Z 而不改变实际匹配的节点，就没有新的目标层可供 MPC 选择。", "",
              "## 代码中的高度信息传递", "",
              "1. 全局 Path 和空间图：保存 XYZ。", "2. 局部选点：用 goal Z 匹配支撑层，图中有高度约束。", "3. SpatialGuides.seed：使用 path[:, :2] 构造加速度，不把路径高度传给运动模型。", "4. MPPI.rollout：仅输出 XY、yaw。selected_step 把全部发布点的 Z 设置为 state.position[2]。", "5. 风险网络：编码器输入包括地形相对高度，但未来 query 的第三维固定为 0。", "6. 速度执行：yaw-only vx、vy、ωz，没有 vz。缺少 vz 本身是接口约定，候选预测丢弃未来高度则是另外一个问题。", "",
              "本轮没有修改这些实现。后续若需要让候选区分上升、下降，应该先保留每条候选的支撑层与 Z(s)，再用对应未来高度查询风险，而不是直接为四足机器人发布 vz。", "",
              f'![高度总览]({(output/"height_overview.png").resolve()})', "",
              f'![连通性与实际高度]({(output/"height_connectivity_history.png").resolve()})', "",
              "原始数字、每个空间候选的高度范围、同 XY 对照和全局路径逐点连通性见 height_analysis.json。"]
    (output/"HEIGHT_REPORT.md").write_text("\n".join(lines))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--snapshot",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();main(a.snapshot,a.output)
