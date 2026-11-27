"""Plot the actual GVF fields computed from a recorded XYZ/trav_cost snapshot."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

from planner.GVF_planner.plan_env.cost_field.goal_value import build_goal_field
from planner.GVF_planner.plan_env.cost_field.risk_distance import RiskDistanceField
from planner.GVF_planner.plan_env.cost_field.tomogram import SupportGraph, Tomogram


def _trace(successor, start):
    nodes = []
    while start >= 0:
        nodes.append(start)
        start = successor[start]
    return np.asarray(nodes, dtype=int)


def load_snapshot_fields(snapshot, checkpoint, *, body_height):
    """读取快照并重建云端、机体、目标和风险场。"""
    with np.load(snapshot, allow_pickle=False) as data:
        cloud, body, goal = (data[name] for name in ("cost_cloud", "start", "goal"))
    tomo = Tomogram.observed(cloud, body, width=6.4)
    graph = SupportGraph(tomo)
    goals = build_goal_field(graph, goal, body_height=body_height)
    if goals.goal_node < 0:
        raise ValueError("The recorded goal cannot be matched to an observed support")
    risk = RiskDistanceField.from_checkpoint(checkpoint).query_support(graph, body, body_height=body_height)

    support = body - [0.0, 0.0, body_height]
    start = graph.match_column(support)
    if start < 0:
        start = graph.match(support)
    return cloud, body, graph, goals, risk, start


def plot_snapshot(snapshot, checkpoint, output, *, body_height, title):
    """绘制单帧代价场、风险和策略结果。"""
    cloud, body, graph, goals, risk, start = load_snapshot_fields(
        snapshot, checkpoint, body_height=body_height
    )
    tomo = graph.tomo
    layer = graph.cells[goals.goal_node if start < 0 else start, 0]
    visible = np.flatnonzero(graph.cells[:, 0] == layer)
    ix, iy = graph.cells[visible, 1:].T
    route = _trace(goals.successor, start) if start >= 0 and np.isfinite(goals.value[start]) else []
    route_xyz = graph.xyz[route] if len(route) else np.empty((0, 3))
    lower = tomo.origin - tomo.resolution / 2
    upper = lower + np.array(tomo.cost.shape[1:]) * tomo.resolution
    extent = [lower[0], upper[0], lower[1], upper[1]]

    plt.rcParams.update(
        {
            "font.sans-serif": ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "font.size": 10,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 9.9), layout="constrained")
    fig.suptitle(title, fontsize=18, fontweight="bold")
    observed, value, distance, profile = axes.ravel()
    for ax in (observed, value, distance):
        ax.set(
            xlabel="世界 X (m)",
            ylabel="世界 Y (m)",
            aspect="equal",
            xlim=extent[:2],
            ylim=extent[2:],
            facecolor="#e8edf1",
        )

    observed_map = observed.imshow(
        tomo.cost[layer].T,
        origin="lower",
        extent=extent,
        cmap="viridis",
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )
    observed.set_title("A · 踏面观测代价")
    fig.colorbar(observed_map, ax=observed, shrink=0.86, label="trav_cost")

    value_plane = np.full(tomo.cost.shape[1:], np.nan)
    value_plane[ix, iy] = goals.value[visible]
    value_plane[~np.isfinite(value_plane)] = np.nan
    value_map = value.imshow(
        value_plane.T, origin="lower", extent=extent, cmap="viridis_r", vmin=0, interpolation="nearest"
    )
    arrow_nodes = visible[(ix % 4 == 0) & (iy % 4 == 0) & (goals.successor[visible] >= 0)]
    positions = graph.xyz[arrow_nodes]
    directions = goals.direction[arrow_nodes]
    value.quiver(
        *positions[:, :2].T,
        *directions[:, :2].T,
        angles="xy",
        scale_units="xy",
        scale=4,
        width=0.005,
        color="#172b3a",
        edgecolor="white",
        linewidth=0.35,
    )
    value.set_title("目标价值与方向")
    fig.colorbar(value_map, ax=value, shrink=0.86, label="到目标的加权路长 (m)")

    risk_plane = np.full(tomo.cost.shape[1:], np.nan)
    risk_plane[ix, iy] = risk[visible]
    risk_map = distance.imshow(
        risk_plane.T,
        origin="lower",
        extent=extent,
        cmap="coolwarm_r",
        norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1),
        interpolation="nearest",
    )
    distance.set_title("C · 有符号风险距离")
    fig.colorbar(risk_map, ax=distance, shrink=0.86, label="预测距离 (m)")

    for ax in (observed, value, distance):
        if len(route):
            ax.plot(*route_xyz[:, :2].T, color="white", lw=3.3, zorder=3)
            ax.plot(*route_xyz[:, :2].T, color="#263a4b", lw=1.35, zorder=4)
        ax.scatter(*body[:2], c="#263a4b", edgecolors="white", marker="s", s=41, zorder=5)
        ax.scatter(
            *graph.xyz[goals.goal_node, :2], c="#bc3966", edgecolors="white", marker="*", s=105, zorder=6
        )

    profile.set(title="沿目标场后继路径", xlabel="沿合法边累计路长 (m)", ylabel="预测风险距离 (m)")
    if len(route):
        arc = np.r_[0.0, np.linalg.norm(np.diff(route_xyz, axis=0), axis=1).cumsum()]
        profile.axhline(0, color="#84919c", lw=1, ls="--")
        profile.plot(arc, risk[route], color="#25669d", lw=2, marker=".", ms=4)
        value_axis = profile.twinx()
        value_axis.plot(arc, goals.value[route], color="#805a99", lw=1.6, ls="--")
        value_axis.set_ylabel("剩余加权路长 (m)", color="#805a99")
        profile.set(xlim=(0, max(0.1, float(arc[-1]))))
    else:
        profile.text(0.5, 0.5, "当前机身到目标无可达路径", ha="center", transform=profile.transAxes)
    profile.grid(alpha=0.24)
    profile.legend(
        handles=[
            Line2D([], [], c="#25669d", label="C 风险距离"),
            Line2D([], [], c="#805a99", ls="--", label="目标价值"),
        ],
        loc="upper right",
        frameon=False,
    )

    fig.supxlabel(
        "■ 机身观测位置    ★ 目标支撑    实线为目标场后继路径    "
        f"{len(cloud):,} 个输入点 · 观测切片 {layer} · body height {body_height:.2f} m",
        fontsize=10,
    )
    fig.savefig(output, dpi=170)
    plt.close(fig)
    print(
        f"{output} | graph nodes={len(graph.xyz)}, selected layer={layer}, "
        f"reachable={np.isfinite(goals.value).sum()}, plotted route nodes={len(route)}"
    )


def main():
    """命令行入口：绘制 GVF 快照。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True, help="NPZ with cost_cloud, start, goal")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--body-height", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title", default="GVF · 实录快照回放")
    args = parser.parse_args()
    plot_snapshot(args.snapshot, args.checkpoint, args.output, body_height=args.body_height, title=args.title)


if __name__ == "__main__":
    main()
