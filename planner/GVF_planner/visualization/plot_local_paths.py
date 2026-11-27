"""Compare GVF short-path rankings on a recorded XYZ/trav_cost snapshot."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

from planner.GVF_planner.path_searching.local_paths import rank_local_paths
from planner.GVF_planner.visualization.plot_fields import load_snapshot_fields


def plot_local_paths(
    snapshot, checkpoint, output, *, body_height, horizon_m, clearance_m, risk_weight, title
):
    """绘制局部候选路径与风险/净空。"""
    cloud, body, graph, goal, risk, start = load_snapshot_fields(
        snapshot, checkpoint, body_height=body_height
    )
    ranking = rank_local_paths(
        graph, goal, risk, start, horizon_m=horizon_m, clearance_m=clearance_m, risk_weight=risk_weight
    )
    if not ranking.goal_only:
        raise ValueError("No goal-progressing path within the requested lookahead")

    selected = (ranking.goal_only[0], ranking.with_risk[0])
    labels = ("仅目标价值", "目标价值 + C")
    colors = ("#234c76", "#c06728")
    styles = ("--", "-")
    nodes = tuple(np.asarray(path.nodes) for path in selected)
    routes = tuple(graph.xyz[path] for path in nodes)
    extent_lo = graph.tomo.origin - graph.tomo.resolution / 2
    extent_hi = extent_lo + graph.tomo.resolution * np.array(graph.tomo.cost.shape[1:])
    extent = [extent_lo[0], extent_hi[0], extent_lo[1], extent_hi[1]]
    view_layer = graph.cells[start, 0]
    visible = np.flatnonzero(graph.cells[:, 0] == view_layer)
    ix, iy = graph.cells[visible, 1:].T
    value_plane = np.full(graph.tomo.cost.shape[1:], np.nan)
    value_plane[ix, iy] = np.where(np.isfinite(goal.value[visible]), goal.value[visible], np.nan)
    risk_plane = np.full_like(value_plane, np.nan)
    risk_plane[ix, iy] = risk[visible]
    both = np.concatenate(routes)
    zoom_lo = both[:, :2].min(axis=0) - 0.24
    zoom_hi = both[:, :2].max(axis=0) + 0.24
    zoom_center = (zoom_lo + zoom_hi) / 2
    zoom_size = float((zoom_hi - zoom_lo).max())
    zoom_lo = zoom_center - zoom_size / 2
    zoom_hi = zoom_center + zoom_size / 2

    plt.rcParams.update(
        {
            "font.sans-serif": ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "font.size": 10,
        }
    )
    fig, axes = plt.subplots(
        2, 2, figsize=(11, 9.1), layout="constrained", gridspec_kw={"height_ratios": [1.45, 1]}
    )
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.915))
    fig.text(0.5, 0.985, title, ha="center", va="top", fontsize=18, fontweight="bold")
    full, zoom, risk_profile, goal_profile = axes.ravel()
    for axis in (full, zoom):
        axis.set(xlabel="世界 X (m)", ylabel="世界 Y (m)", aspect="equal", facecolor="#e8edf1")

    value_image = full.imshow(
        value_plane.T, origin="lower", extent=extent, vmin=0, cmap="viridis_r", interpolation="nearest"
    )
    full.set_title("目标价值与短路径全貌")
    fig.colorbar(value_image, ax=full, shrink=0.87, label="到目标的加权路长 (m)")

    risk_image = zoom.imshow(
        risk_plane.T,
        origin="lower",
        extent=extent,
        cmap="coolwarm_r",
        norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1),
        interpolation="nearest",
    )
    zoom.set(
        title="局部放大 · C 避险方向的 XY 投影", xlim=(zoom_lo[0], zoom_hi[0]), ylim=(zoom_lo[1], zoom_hi[1])
    )
    fig.colorbar(risk_image, ax=zoom, shrink=0.87, label="有符号风险距离 (m)")
    arrows = visible[(ix % 2 == 0) & (iy % 2 == 0)]
    positions = graph.xyz[arrows, :2]
    directions = ranking.risk_direction[arrows, :2]
    keep = ((positions > zoom_lo + 0.10) & (positions < zoom_hi - 0.10)).all(axis=1)
    keep &= np.linalg.norm(directions, axis=1) > 0.01
    zoom.quiver(
        *positions[keep].T,
        *directions[keep].T,
        angles="xy",
        scale_units="xy",
        scale=10,
        color="#293844",
        alpha=0.74,
        width=0.004,
        zorder=2,
    )

    for path, route, ids, color, style in zip(selected, routes, nodes, colors, styles):
        for axis in (full, zoom):
            axis.plot(*route[:, :2].T, c="white", lw=4.3, ls=style, zorder=3)
            axis.plot(*route[:, :2].T, c=color, lw=2.05, ls=style, zorder=4)
            axis.scatter(*route[-1, :2], c=color, s=35, edgecolors="white", zorder=5)
        arc = np.r_[0.0, np.linalg.norm(np.diff(route, axis=0), axis=1).cumsum()]
        risk_profile.plot(
            arc, risk[ids], ls=style, lw=2, color=color, label=f"{path.min_risk_distance_m:+.3f} m"
        )
        goal_profile.plot(
            arc, goal.value[ids], ls=style, lw=2, color=color, label=f"{path.remaining_value:.3f} m"
        )

    for axis in (full, zoom):
        axis.scatter(*body[:2], c="#243543", edgecolors="white", marker="s", s=42, zorder=6)
    full.scatter(*graph.xyz[goal.goal_node, :2], c="#bb3563", edgecolors="white", marker="*", s=110, zorder=6)
    markers = [
        Line2D([], [], c=color, ls=style, lw=2, label=label)
        for color, style, label in zip(colors, styles, labels)
    ]
    markers += [
        Line2D([], [], c="#243543", marker="s", ls="none", label="机身观测位置"),
        Line2D([], [], c="#bb3563", marker="*", ls="none", markersize=9, label="实录局部目标"),
    ]
    fig.legend(
        handles=markers,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.942),
        ncol=4,
        frameon=False,
        borderaxespad=0,
    )

    risk_profile.axhline(0.0, color="#818b96", lw=1, ls=":", zorder=0)
    risk_profile.set(title="沿路径的风险距离", ylabel="C (m)")
    goal_profile.set(title="沿路径的剩余目标价值", ylabel="加权路长 (m)")
    for axis, name in ((risk_profile, "路径最低值"), (goal_profile, "路径末端值")):
        axis.set(xlabel="沿合法边累计路长 (m)", xlim=(0, horizon_m + 0.02))
        axis.grid(alpha=0.23)
        axis.legend(title=name, loc="best", frameon=False)

    fig.supxlabel(
        f"{len(cloud):,} 个输入点  ·  {len(ranking.goal_only)} 条共同候选  ·  "
        f"前视 {horizon_m:.2f} m  ·  C 软惩罚权重 {risk_weight:g}  ·  "
        f"风险距离参考 {clearance_m:.2f} m",
        fontsize=10,
    )
    fig.savefig(output, dpi=170)
    plt.close(fig)
    print(f"{output} | candidates={len(ranking.goal_only)}")
    for label, path in zip(labels, selected):
        print(
            f"{label}: length={path.length_m:.3f} m, remaining V={path.remaining_value:.3f}, "
            f"min C={path.min_risk_distance_m:+.3f} m, risk score={path.risk_score:.3f}"
        )


def main():
    """命令行入口：绘制局部路径快照。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True, help="NPZ with cost_cloud, start, goal")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--body-height", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--horizon", type=float, default=1.5)
    parser.add_argument("--clearance", type=float, default=0.10)
    parser.add_argument("--risk-weight", type=float, default=0.5)
    parser.add_argument("--title", default="GVF · 实录短路径对照")
    args = parser.parse_args()
    plot_local_paths(
        args.snapshot,
        args.checkpoint,
        args.output,
        body_height=args.body_height,
        horizon_m=args.horizon,
        clearance_m=args.clearance,
        risk_weight=args.risk_weight,
        title=args.title,
    )


if __name__ == "__main__":
    main()
