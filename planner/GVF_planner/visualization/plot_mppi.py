"""Plot GVF MPPI rollouts on a recorded XYZ/trav_cost snapshot."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from planner.GVF_planner.path_searching.mppi import sample_mppi_paths
from planner.GVF_planner.visualization.plot_fields import _trace, load_snapshot_fields


def plot_replay(snapshot, checkpoint, output, *, body_height, seed, title):
    """回放 MPPI 轨迹并绘制控制结果。"""
    _, _, graph, goal, risk, start = load_snapshot_fields(snapshot, checkpoint, body_height=body_height)
    result = sample_mppi_paths(graph, goal, risk, start, seed=seed)
    ranking = result.ranking
    if not ranking.with_risk:
        raise ValueError("No sampled path reduced the remaining goal value")

    plt.rcParams.update(
        {
            "font.sans-serif": ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "font.size": 10,
        }
    )
    fig, axes = plt.subplots(
        2, 2, figsize=(10.8, 8.4), layout="constrained", gridspec_kw={"height_ratios": (2.3, 1)}
    )
    fig.suptitle(title, fontsize=17, fontweight="bold")
    rollout_color = "#347d9c"
    start_xy = graph.xyz[start, :2]
    goal_xy = graph.xyz[goal.goal_node, :2]
    guide = graph.xyz[_trace(goal.successor, start)]
    selected = (
        (ranking.goal_only[0], "#74459b", "--", "目标价值 + 转角"),
        (ranking.with_risk[0], "#c06223", "-", "目标价值 + 转角 + C"),
    )

    plotted = np.concatenate(
        [graph.xyz[batch.nodes[batch.nodes >= 0], :2] for batch in result.rounds] + [guide[:, :2]]
    )
    lower, upper = plotted.min(axis=0) - 0.24, plotted.max(axis=0) + 0.24
    for i, (ax, batch) in enumerate(zip(axes[0], result.rounds), start=1):
        extent = (graph.xyz[:, :2] >= lower).all(axis=1) & (graph.xyz[:, :2] <= upper).all(axis=1)
        terrain = ax.scatter(
            *graph.xyz[extent, :2].T,
            c=graph.cost[extent],
            marker="s",
            s=7,
            cmap="viridis_r",
            vmin=0.0,
            vmax=0.8,
            alpha=0.45,
            edgecolors="none",
            rasterized=True,
        )
        valid = np.isfinite(batch.scores)
        for mask, color, alpha in ((~valid, "#687580", 0.14), (valid, rollout_color, 0.085)):
            paths = [graph.xyz[nodes[nodes >= 0], :2] for nodes in batch.nodes[mask]]
            ax.add_collection(LineCollection(paths, colors=color, linewidths=0.7, alpha=alpha))
        ax.plot(*guide[:, :2].T, color="white", lw=3.0, zorder=3)
        ax.plot(*guide[:, :2].T, color="#314855", lw=1.1, ls=":", zorder=4)
        if i == len(result.rounds):
            for path, color, style, _ in reversed(selected):
                xy = graph.xyz[list(path.nodes), :2]
                ax.plot(*xy.T, color=color, ls=style, lw=2.1, zorder=5)
        ax.scatter(*start_xy, c="#173547", marker="s", s=42, edgecolors="white", zorder=6)
        ax.scatter(*goal_xy, c="#b83561", marker="*", s=102, edgecolors="white", zorder=6)
        ax.set(
            title=f"第 {i} 轮 · {valid.sum()}/{len(valid)} 条降低目标价值",
            xlim=(lower[0], upper[0]),
            ylim=(lower[1], upper[1]),
            xlabel="世界 X (m)",
            ylabel="世界 Y (m)",
            aspect="equal",
            facecolor="#eef2f4",
        )
    fig.colorbar(terrain, ax=axes[0], shrink=0.82, label="合法支撑上的 trav_cost (A)")

    risk_axis, height_axis = axes[1]
    for path, color, style, _ in reversed(selected):
        nodes = list(path.nodes)
        xyz = graph.xyz[nodes]
        distance = np.r_[0.0, np.linalg.norm(np.diff(xyz, axis=0), axis=1).cumsum()]
        risk_axis.plot(distance, risk[nodes], color=color, ls=style, marker=".", lw=1.7)
        height_axis.plot(distance, xyz[:, 2], color=color, ls=style, marker=".", lw=1.7)
    risk_axis.axhline(0.0, color="#6e7980", ls=":", lw=1.0)
    risk_axis.set(ylabel="有符号风险距离 C (m)")
    height_axis.set(ylabel="支撑高度 Z (m)")
    for ax in axes[1]:
        ax.set(xlabel="沿合法支撑边累计路长 (m)")
        ax.grid(alpha=0.25)
    fig.legend(
        handles=[
            Line2D([], [], color=rollout_color, label="采样路径"),
            Line2D([], [], color="#314855", ls=":", label="目标价值引导"),
            *[Line2D([], [], color=c, ls=s, label=label) for _, c, s, label in selected],
        ],
        loc="outside lower center",
        ncols=4,
        frameon=False,
    )
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f"{output} | unique candidates={len(ranking.with_risk)}")
    for i, batch in enumerate(result.rounds, start=1):
        print(f"Round {i}: {np.isfinite(batch.scores).sum()}/{len(batch.scores)} eligible")
    for path, _, _, label in selected:
        print(
            f"{label}: arc={path.length_m:.3f} m, residual={path.remaining_value:.3f}, "
            f"turn={np.rad2deg(path.turn_rad):.1f} deg, min C={path.min_risk_distance_m:+.3f} m"
        )


def main():
    """命令行入口：绘制 MPPI 回放。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--body-height", type=float, default=0.32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--title", default="GVF · MPPI 支撑图采样")
    args = parser.parse_args()
    plot_replay(
        args.snapshot,
        args.checkpoint,
        args.output,
        body_height=args.body_height,
        seed=args.seed,
        title=args.title,
    )


if __name__ == "__main__":
    main()
