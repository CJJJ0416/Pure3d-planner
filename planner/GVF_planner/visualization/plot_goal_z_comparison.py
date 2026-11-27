"""Sweep goal Z at fixed XY on a frozen Gazebo Entry Cost observation."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize

from planner.GVF_planner.config.settings import DEFAULT_SETTINGS
from planner.GVF_planner.plan_env.cost_field.goal_value import build_goal_field
from planner.GVF_planner.plan_env.cost_field.tomogram import SupportGraph, Tomogram
from planner.GVF_planner.traj_utils.support_motion import match_body
from planner.GVF_planner.visualization.plot_stair_goal_fields import component_at, trace

INK = "#153244"
LOW = "#147d94"
HIGH = "#5855a0"
MISS = "#b54b3a"


def plot(snapshot, output, xy):
    """绘制不同 goal Z 下的目标场对比。"""
    with np.load(snapshot, allow_pickle=False) as row:
        body, bounds, cloud, stamp, manual = (
            row[name] for name in ("body", "bounds", "cloud", "stamp", "goal")
        )
    height = DEFAULT_SETTINGS.body_height_m
    graph = SupportGraph(Tomogram.observed(cloud, bounds.mean(axis=0), bounds=bounds, height_origin=body[2]))
    start = match_body(graph, body, height)
    if start < 0:
        raise ValueError("The recorded pose has no support in this snapshot")
    origin = graph.xyz[start]
    reachable = component_at(graph, start, forward=True)
    near = reachable[np.linalg.norm(graph.xyz[reachable, :2] - xy, axis=1) < 0.02]
    support_z = np.unique(graph.xyz[near, 2])
    if len(support_z) < 2 or support_z[-1] - support_z[0] < 0.06:
        raise ValueError("Pick an XY column with two distinct, reachable support heights")

    requested = [float(support_z[0]) + height, float(support_z[-1]) + height, float(manual[2])]
    fields = [
        build_goal_field(graph, [*xy, z], body_height=height, bounds=bounds, start_node=start)
        for z in requested
    ]
    if fields[2].goal_node >= 0:
        raise ValueError("The high-Z example is expected to have no matching support")
    paths = [trace(graph, f, start) for f in fields[:2]]
    for path in paths:
        if not np.allclose(path[-1, :2], xy, atol=2e-4):
            raise ValueError("The XY of the valid support goals must be the same")

    higher_first = reachable[np.argsort(-graph.xyz[reachable, 2], kind="stable")]
    _, index = np.unique(graph.cells[higher_first, 1:], axis=0, return_index=True)
    shown = higher_first[index]
    ix, iy = graph.cells[shown, 1:].T
    xyz = graph.xyz[shown]
    grid_shape = graph.tomo.cost.shape[1:]
    extent = (bounds[0, 0], bounds[1, 0], bounds[0, 1], bounds[1, 1])
    maximum = max(f.value[np.isfinite(f.value)].max() for f in fields[:2])
    norm = Normalize(0.0, maximum)
    cmap = LinearSegmentedColormap.from_list("goal value", ["#fff4d4", "#dce9e7", "#95b3bd", "#58788b"])
    cmap.set_bad("#e9edf0")

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Noto Sans CJK SC", "DejaVu Sans"],
            "axes.labelcolor": INK,
            "text.color": INK,
            "axes.edgecolor": "#9baeba",
            "xtick.color": "#456173",
            "ytick.color": "#456173",
            "font.size": 11,
        }
    )
    background = "#f4f7f8"
    fig = plt.figure(figsize=(15.3, 8.6), layout="constrained", facecolor=background)
    fig.get_layout_engine().set(rect=(0.0, 0.057, 1.0, 0.839))
    layout = fig.add_gridspec(2, 3, height_ratios=(2.75, 1.12))
    axes = [fig.add_subplot(layout[0, i]) for i in range(3)]
    side = fig.add_subplot(layout[1, :])
    fig.suptitle("固定目标 XY，改变目标 Z", x=0.038, y=0.979, ha="left", weight="bold", fontsize=23)
    fig.text(
        0.038,
        0.918,
        f"Gazebo 当前实录  ·  Cost {stamp * 1e-9:.3f} s  ·  " f"目标 XY = ({xy[0]:.2f}, {xy[1]:.2f}) m",
        fontsize=12,
        color="#456173",
    )

    heatmap = None
    for i, (ax, field, z, color, title) in enumerate(
        zip(axes, fields, requested, (LOW, HIGH, MISS), ("较低踏面", "较高踏面", "抬到人工 goal 的高度"))
    ):
        image = np.full(grid_shape, np.nan)
        if i < 2:
            values = field.value[shown]
            image[ix, iy] = np.where(np.isfinite(values), values, np.nan)
            heatmap = ax.imshow(
                image.T, origin="lower", extent=extent, cmap=cmap, norm=norm, interpolation="nearest"
            )
            arrows = shown[(ix % 5 == 2) & (iy % 5 == 2) & (field.successor[shown] >= 0)]
            dz = graph.xyz[field.successor[arrows], 2] - graph.xyz[arrows, 2]
            arrow_colors = np.where(dz > 0.035, "#1f6093", np.where(dz < -0.035, "#a84a35", "#4e606c"))
            ax.quiver(
                *graph.xyz[arrows, :2].T,
                *field.direction[arrows, :2].T,
                color=arrow_colors,
                angles="xy",
                scale_units="xy",
                scale=3.4,
                width=0.006,
                headwidth=3.9,
                linewidths=0.23,
                edgecolors="white",
                zorder=3,
            )
            route = paths[i]
            ax.plot(*route[:, :2].T, color="white", lw=4.5, zorder=4)
            ax.plot(*route[:, :2].T, color=color, lw=2.3, zorder=5)
            ax.scatter(*route[-1, :2], color=color, marker="*", s=186, edgecolors="white", zorder=6)
            result = f"支撑 Z {route[-1, 2]:.3f} m  ·  起点价值 {field.value[start]:.2f} m"
        else:
            image[ix, iy] = 1.0
            terrain = LinearSegmentedColormap.from_list("observed support", ["#c9d6dd", "#c9d6dd"])
            terrain.set_bad("#e9edf0")
            ax.imshow(
                image.T,
                origin="lower",
                extent=extent,
                cmap=terrain,
                vmin=0.0,
                vmax=1.0,
                interpolation="nearest",
            )
            ax.scatter(*xy, marker="x", s=112, color=color, linewidth=2.7)
            result = "无匹配支撑 · 无目标方向"
        ax.scatter(*origin[:2], marker="s", s=52, color=INK, edgecolor="white", zorder=7)
        ax.set_title(f"{title}\n机身目标 Z = {z:.3f} m", color=color, fontsize=14, weight="bold", loc="left")
        ax.text(
            0.025,
            0.975,
            result,
            transform=ax.transAxes,
            va="top",
            fontsize=9.6,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.94, pad=3.0),
        )
        ax.set(aspect="equal", xlim=extent[:2], ylim=extent[2:], xlabel="世界 X (m)", ylabel="世界 Y (m)")
    fig.colorbar(heatmap, ax=axes, shrink=0.77, pad=0.016, label="目标价值 · 剩余加权路长 (m)")

    side.scatter(*xyz[:, (0, 2)].T, color="#91a9b7", s=7, alpha=0.28, zorder=1)
    side.axvline(xy[0], color="#90a3ae", ls=":", lw=1.0)
    for path, color, label in zip(paths, (LOW, HIGH), ("较低踏面", "较高踏面")):
        side.plot(*path[:, (0, 2)].T, color=color, marker=".", ms=3.2, lw=2.15, label=label, zorder=3)
        side.scatter(*path[-1, (0, 2)], marker="*", s=122, color=color, edgecolors="white", zorder=4)
    side.scatter(*origin[[0, 2]], marker="s", s=50, color=INK, edgecolor="white", zorder=5)
    side.scatter(
        xy[0],
        requested[2] - height,
        marker="x",
        color=MISS,
        s=65,
        linewidth=2.0,
        label="高 Z 请求对应的踏面高度",
        zorder=4,
    )
    side.set_title("沿 Y 投影 · 同一 XY 可以有两层踏面", loc="left", weight="bold", fontsize=13)
    side.set(xlim=(bounds[0, 0], bounds[1, 0]), xlabel="世界 X (m)", ylabel="支撑 Z (m)", facecolor="white")
    side.grid(axis="y", alpha=0.23)
    side.legend(frameon=False, loc="upper left", ncol=3, fontsize=10)
    fig.text(
        0.038,
        0.019,
        "■ 机器人支撑　★ 匹配目标　× 没有匹配的请求　箭头为合法边的 XY 投影　机身目标 Z = 支撑 Z + 0.32 m",
        fontsize=10,
        color="#456173",
    )
    fig.savefig(output, dpi=160, facecolor=background)
    plt.close(fig)

    for z, field in zip(requested, fields):
        print(
            f"goal Z={z:.6f} {field.kind} anchor={graph.xyz[field.goal_node] if field.goal_node >= 0 else None} "
            f"start_direction={field.direction[start]} start_value={field.value[start]:.4f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--xy", type=float, nargs=2, required=True, metavar=("X", "Y"))
    args = parser.parse_args()
    plot(args.snapshot, args.output, args.xy)
