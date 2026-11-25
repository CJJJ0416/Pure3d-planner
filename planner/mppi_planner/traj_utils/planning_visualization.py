"""Periodic numerical evidence. Plotting is outside controller timing."""

from pathlib import Path

import numpy as np
import torch


def snapshot(scene, model, episode, archive, candidates, path, title):
    """保存离线轨迹、候选与风险分布快照。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    position = np.asarray(archive["position"])
    command = np.asarray(archive["command"])
    time = np.asarray(archive["time"])
    goal = np.asarray(episode["goals"])
    fig = plt.figure(figsize=(14, 9), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[2.2, 1])
    route = fig.add_subplot(grid[0, 0])
    local = fig.add_subplot(grid[0, 1])
    speed = fig.add_subplot(grid[1, :])
    extent = [
        scene.origin[0] - 0.05,
        scene.origin[0] + scene.cost.shape[0] * 0.1 - 0.05,
        scene.origin[1] - 0.05,
        scene.origin[1] + scene.cost.shape[1] * 0.1 - 0.05,
    ]
    im = route.imshow(scene.cost.T, origin="lower", extent=extent, cmap="RdYlGn_r", vmin=0, vmax=1)
    route.plot(position[:, 0], position[:, 1], color="#1767c1", lw=2, label="executed")
    route.scatter(*position[0, :2], marker="s", c="black", label="start")
    route.scatter(goal[:, 0], goal[:, 1], marker="*", c="#1d154c", s=90, label="local goals")
    for i, g in enumerate(goal):
        route.annotate(str(i + 1), g[:2], xytext=(4, 5), textcoords="offset points")
    points = np.vstack((position[:, :2], goal[:, :2]))
    lo, hi = points.min(0) - 1.0, points.max(0) + 1.0
    # Keep natural metric aspect but avoid the large blank legend margin in the baseline plots.
    route.set(
        xlim=(lo[0], hi[0]),
        ylim=(lo[1], hi[1]),
        aspect="equal",
        xlabel="world X (m)",
        ylabel="world Y (m)",
        title="Executed prefix and raw cost",
    )
    route.legend(loc="best", fontsize=8)
    fig.colorbar(im, ax=route, fraction=0.04, label="raw trav_cost")
    center = position[-1]
    axis = np.linspace(-1.8, 1.8, 27)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    q = torch.tensor(np.c_[x.ravel(), y.ravel(), np.zeros(x.size)], dtype=torch.float32)[None].requires_grad_(
        True
    )
    with torch.no_grad():
        encoded = model.encode(torch.from_numpy(scene.patch(center)[None]))
    d, _ = model.query(encoded, q)
    gradient = torch.autograd.grad(d.sum(), q)[0][0, :, :2].detach().numpy()
    xy = center[:2] + q.detach().numpy()[0, :, :2]
    local.scatter(
        xy[:, 0], xy[:, 1], c=d.detach().numpy().ravel(), cmap="coolwarm_r", vmin=-1, vmax=1, s=15, alpha=0.65
    )
    ids = np.arange(len(xy))[::7]
    direction = gradient[ids] / np.maximum(np.linalg.norm(gradient[ids], axis=1, keepdims=True), 1e-3)
    local.quiver(
        xy[ids, 0], xy[ids, 1], direction[:, 0], direction[:, 1], scale=25, width=0.003, color="#555555"
    )
    local.plot(position[-30:, 0], position[-30:, 1], color="#1767c1", lw=2, label="executed")
    for i, candidate in enumerate(candidates):
        p = np.vstack((center, np.asarray(candidate["path"])))
        color = ["#df7400", "#0d9c9e", "#a53daa"][i]
        local.plot(
            p[:, 0],
            p[:, 1],
            color=color,
            lw=3 if candidate["selected"] else 1.5,
            label=f"G{candidate['group']} J={candidate['score']:.2f}, risk={candidate['mean_risk']:.2f}, dmin={candidate['min_risk_distance']:.2f}m",
        )
    local.set(
        xlim=(center[0] - 1.9, center[0] + 1.9),
        ylim=(center[1] - 1.9, center[1] + 1.9),
        aspect="equal",
        xlabel="world X (m)",
        ylabel="world Y (m)",
        title="Candidates and learned risk-distance direction",
    )
    local.legend(loc="best", fontsize=7)
    speed.plot(time, command[:, 0], label="body vx", color="#1767c1")
    speed.plot(time, command[:, 1], label="body vy", color="#e77616")
    speed.plot(
        time,
        np.linalg.norm(np.asarray(archive["velocity"]), axis=1),
        label="absolute speed",
        color="#424242",
        alpha=0.8,
    )
    for stop in archive["switches"]:
        index = stop["sample"]
        speed.axvline(time[index], color="teal", alpha=0.6)
        route.scatter(*position[index, :2], facecolors="none", edgecolors="cyan", s=100)
    speed.axhline(0, color="gray", lw=0.5)
    speed.set(
        xlabel="numerical time (s)",
        ylabel="velocity (m/s)",
        title="Executed velocity, cyan lines: confirmed arrivals",
    )
    speed.legend(loc="best", ncol=3)
    fig.suptitle(title)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=125)
    plt.close(fig)
