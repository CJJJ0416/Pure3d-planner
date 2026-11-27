"""Compare upstairs and downstairs GVF goal fields on a frozen stair observation."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D

from planner.GVF_planner.plan_env.cost_field.goal_value import build_goal_field
from planner.GVF_planner.plan_env.cost_field.tomogram import SupportGraph, Tomogram

INK = "#152f40"
UP = "#14628e"
DOWN = "#aa4730"
LEVEL = "#566571"
BACKGROUND = "#f4f7f8"


def component_at(graph, start, *, forward=False):
    """计算包含起点的支撑连通分量。"""
    rows, slots = np.nonzero(graph.neighbors >= 0)
    edges = csr_matrix(
        (np.ones(len(rows)), (rows, graph.neighbors[rows, slots])), shape=(len(graph.xyz), len(graph.xyz))
    )
    if forward:
        return breadth_first_order(edges, start, directed=True, return_predecessors=False)
    _, component = connected_components(edges, connection="strong")
    return np.flatnonzero(component == component[start])


def trace(graph, field, start):
    """沿目标场后继追踪到终点。"""
    if field.kind != "support_goal" or not np.isfinite(field.value[start]):
        raise ValueError("Both requested targets must resolve to reachable supports")
    nodes = [start]
    while field.successor[nodes[-1]] >= 0:
        source = nodes[-1]
        target = field.successor[source]
        if target not in graph.neighbors[source] or field.value[target] >= field.value[source]:
            raise ValueError("The goal field contains an invalid successor")
        nodes.append(target)
    if field.value[nodes[-1]] != 0.0:
        raise ValueError("The successor chain did not reach the support goal")
    return graph.xyz[nodes]


def plot(snapshot, output, *, downstairs, body_height, label):
    """绘制楼梯目标场快照。"""
    with np.load(snapshot, allow_pickle=False) as data:
        cloud, body, upstairs_goal = (data[k] for k in ("cost_cloud", "start", "goal"))
    draw_fields(cloud, body, upstairs_goal, downstairs, output, body_height, label)


def plot_ramp(output, *, body_height):
    """绘制坡道目标场示例。"""
    x, y = np.meshgrid(np.arange(-20, 32) / 10.0, np.arange(-17, 18) / 10.0, indexing="ij")
    ramp_end = 2.4
    z = 0.35 * np.clip(x, 0.0, ramp_end)
    mask = (x <= 0.0) | ((x >= ramp_end) & (abs(y) <= 1.2)) | (abs(y) <= 0.7)
    cloud = np.column_stack((x[mask], y[mask], z[mask], np.full(mask.sum(), 0.12)))
    body = np.array([0.0, 0.0, body_height])
    upstairs_goal = np.array([2.9, 0.2, ramp_end * 0.35 + body_height])
    draw_fields(
        cloud,
        body,
        upstairs_goal,
        (-1.3, -0.7, 0.0),
        output,
        body_height,
        "规则斜坡示例 · 35% 坡度 · 各支撑点 A 相同",
        ramp_end=ramp_end,
    )


def draw_fields(cloud, body, upstairs_goal, downstairs, output, body_height, label, *, ramp_end=None):
    """绘制云端、上下楼目标与场值。"""
    ramp = ramp_end is not None
    step_threshold = 0.012 if ramp else 0.04
    graph = SupportGraph(Tomogram.observed(cloud, body, width=6.4))
    offset = np.array([0.0, 0.0, body_height])
    start = graph.match_column(body - offset, ceiling=body[2])
    if start < 0:
        raise ValueError("The robot pose has no matching support")
    origin = graph.xyz[start]
    fields = [
        build_goal_field(graph, target, body_height=body_height, start_node=start)
        for target in (upstairs_goal, np.asarray(downstairs) + offset)
    ]
    routes = [trace(graph, field, start) for field in fields]
    if not routes[1][-1, 2] <= origin[2] < routes[0][-1, 2]:
        raise ValueError("The first target must be above the start and the second at or below it")

    component = component_at(graph, start, forward=ramp)
    component = component[np.logical_and.reduce([np.isfinite(f.value[component]) for f in fields])]
    # Use an identical support projection for both targets, including the exact robot node.
    highest = component[np.argsort(-graph.xyz[component, 2], kind="stable")]
    _, first = np.unique(graph.cells[highest, 1:], return_index=True, axis=0)
    visible = highest[first]
    visible[(graph.cells[visible, 1:] == graph.cells[start, 1:]).all(axis=1)] = start
    ix, iy = graph.cells[visible, 1:].T
    xyz = graph.xyz[visible]
    grid = graph.tomo
    lo = grid.origin - grid.resolution / 2
    hi = lo + grid.resolution * np.array(grid.cost.shape[1:])
    extent = (lo[0], hi[0], lo[1], hi[1])
    lower, upper = xyz[:, :2].min(axis=0) - 0.23, xyz[:, :2].max(axis=0) + 0.23
    value_cmap = LinearSegmentedColormap.from_list("value", ["#fff4d4", "#cee2e3", "#8eabb9", "#55758a"])
    value_cmap.set_bad("#e9edf1")
    norm = Normalize(0.0, max(field.value[visible].max() for field in fields))

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Noto Sans CJK SC", "DejaVu Sans"],
            "axes.labelcolor": INK,
            "text.color": INK,
            "axes.edgecolor": "#a4b5be",
            "xtick.color": "#436071",
            "ytick.color": "#436071",
            "font.size": 11,
        }
    )
    fig = plt.figure(figsize=(12.4, 8.5), layout="constrained", facecolor=BACKGROUND)
    fig.get_layout_engine().set(rect=(0.0, 0.079, 1.0, 0.851))
    layout = fig.add_gridspec(2, 2, height_ratios=(3.15, 1.25))
    axes = (fig.add_subplot(layout[0, 0]), fig.add_subplot(layout[0, 1]))
    profile = fig.add_subplot(layout[1, :])
    headline = "站在坡脚，坡顶与低层目标的 GVF" if ramp else "同一段楼梯，楼上与楼下目标的 GVF"
    fig.suptitle(headline, x=0.043, y=0.984, ha="left", fontsize=22, weight="bold")
    colors = (UP, DOWN)
    titles = ("目标在坡顶平台", "目标在低层平台") if ramp else ("目标在楼上", "目标在楼下")
    for ax, field, route, color, title in zip(axes, fields, routes, colors, titles):
        value = np.full(grid.cost.shape[1:], np.nan)
        value[ix, iy] = field.value[visible]
        heatmap = ax.imshow(
            value.T, extent=extent, origin="lower", cmap=value_cmap, norm=norm, interpolation="nearest"
        )
        arrows = visible[(ix % 3 == 0) & (iy % 3 == 0) & (field.successor[visible] >= 0)]
        arrows = arrows[arrows != start]
        vectors = field.direction[arrows]
        step_z = graph.xyz[field.successor[arrows], 2] - graph.xyz[arrows, 2]
        arrow_colors = np.where(step_z > step_threshold, UP, np.where(step_z < -step_threshold, DOWN, LEVEL))
        ax.quiver(
            *graph.xyz[arrows, :2].T,
            *vectors[:, :2].T,
            color=arrow_colors,
            angles="xy",
            scale_units="xy",
            scale=4.0,
            width=0.0053,
            headwidth=4.1,
            edgecolors="white",
            linewidths=0.25,
            zorder=3,
        )
        ax.plot(*route[:, :2].T, lw=4.3, color="white", zorder=4)
        ax.plot(*route[:, :2].T, lw=2.3, color=color, zorder=5)
        if len(route) > 1:
            first_vector = field.direction[start, :2]
            first_step_z = route[1, 2] - origin[2]
            first_color = (
                UP if first_step_z > step_threshold else DOWN if first_step_z < -step_threshold else LEVEL
            )
            ax.annotate(
                "",
                xy=origin[:2] + 0.40 * first_vector,
                xytext=origin[:2],
                zorder=7,
                arrowprops=dict(arrowstyle="-|>", color=first_color, lw=2.6, mutation_scale=19),
            )
        ax.scatter(*origin[:2], s=54, marker="s", color=INK, edgecolor="white", zorder=8)
        ax.scatter(*route[-1, :2], s=190, marker="*", color=color, edgecolor="white", zorder=9)
        if ramp:
            ax.annotate(
                "坡脚",
                origin[:2],
                xytext=(-8, -21),
                textcoords="offset points",
                ha="right",
                fontsize=10,
                zorder=9,
            )
        ax.set(
            xlim=(lower[0], upper[0]),
            ylim=(lower[1], upper[1]),
            aspect="equal",
            xlabel="世界 X (m)",
            ylabel="世界 Y (m)",
            facecolor="#e9edf1",
        )
        ax.set_title(
            f"{title}  ·  支撑 Z = {route[-1, 2]:.2f} m",
            loc="left",
            color=color,
            fontsize=15,
            weight="bold",
            pad=8,
        )
        ax.text(
            0.02,
            0.97,
            f"起点剩余代价 {field.value[start]:.2f} m",
            transform=ax.transAxes,
            va="top",
            fontsize=10,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=3.0),
        )
    bar = fig.colorbar(heatmap, ax=axes, shrink=0.83, pad=0.021)
    bar.set_label("目标价值 · 剩余加权路长 (m)")

    profile.scatter(*xyz[:, (0, 2)].T, s=7, color="#a6b9c5", alpha=0.25, zorder=1)
    profile_labels = ("到坡顶", "到低层") if ramp else ("到楼上", "到楼下")
    for path, color, title in zip(routes, colors, profile_labels):
        rise = path[-1, 2] - origin[2]
        profile.plot(
            *path[:, (0, 2)].T,
            color=color,
            lw=2.4,
            marker=".",
            ms=3.2,
            zorder=3,
            label=f"{title} {rise:+.2f} m",
        )
        profile.scatter(*path[-1, (0, 2)], color=color, s=108, marker="*", edgecolor="white", zorder=4)
    profile.axvline(origin[0], ls=":", color="#76909f", lw=1.0, zorder=0)
    if ramp:
        profile.axvline(ramp_end, ls=":", color="#76909f", lw=1.0, zorder=0)
        for name, x in (("低层平台", -1.0), ("斜坡", ramp_end / 2), ("坡顶平台", 2.78)):
            profile.text(x, 0.88, name, transform=profile.get_xaxis_transform(), ha="center", fontsize=10)
    profile.scatter(*origin[[0, 2]], marker="s", color=INK, edgecolor="white", s=54, zorder=5)
    profile.set(xlim=(lower[0], upper[0]), xlabel="世界 X (m)", ylabel="支撑 Z (m)", facecolor="white")
    profile.set_title(
        "坡道侧视 · 沿 Y 投影" if ramp else "楼梯侧视 · 沿 Y 投影", loc="left", fontsize=13, weight="bold"
    )
    profile.grid(axis="y", alpha=0.23)
    profile.legend(loc="lower left", frameon=False, ncol=2, fontsize=10)
    handles = [
        Line2D([], [], marker="s", ls="", color=INK, label="机器人支撑"),
        Line2D([], [], marker="*", ls="", color=INK, label="目标支撑"),
    ]
    names = ("上坡边", "近水平边", "下坡边") if ramp else ("上阶边", "近水平边", "下阶边")
    handles.extend(
        Line2D([], [], marker=r"$\rightarrow$", ls="", color=color, ms=12, label=name)
        for color, name in zip((UP, LEVEL, DOWN), names)
    )
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.03), ncols=5, frameon=False)
    caption = label if ramp else f"{label} 实录 · 重叠 XY 优先显示最高支撑"
    fig.text(0.5, 0.018, f"{caption} · 两列共用支撑图和色标", ha="center", fontsize=10, color="#436071")
    fig.savefig(output, dpi=170, facecolor=BACKGROUND)
    plt.close(fig)

    for title, field, path in zip(profile_labels, fields, routes):
        arc = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
        print(
            f"{title}: support={path[-1].round(3)}, length={arc:.3f}, V={field.value[start]:.3f}, "
            f"first_direction={field.direction[start].round(3)}"
        )
    print(f"Start support={origin.round(3)}. Plot saved to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--snapshot", type=Path)
    inputs.add_argument("--ramp-example", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--down-support", type=float, nargs=3, default=(9.4, 3.3, 4.443), metavar=("X", "Y", "Z")
    )
    parser.add_argument("--body-height", type=float, default=0.32)
    parser.add_argument("--label", default="Cost 1819")
    opt = parser.parse_args()
    if opt.ramp_example:
        plot_ramp(opt.output, body_height=opt.body_height)
    else:
        plot(
            opt.snapshot,
            opt.output,
            downstairs=opt.down_support,
            body_height=opt.body_height,
            label=opt.label,
        )
