"""Summarize completed equal-input cases and draw side-by-side behavior."""

import argparse
import json
from pathlib import Path

import numpy as np


def build(folder, plots=True):
    """汇总运行目录并生成 MPPI 报告。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cases = json.loads((folder / "cases.json").read_text())["cases"]
    backends = ["single_mppi", "grouped_mppi"]
    if (folder / "slsqp").is_dir():
        backends.insert(0, "slsqp")
    report = dict(expected_queries_per_backend=len(cases), backends={})
    lines = [
        "# Equal-input numerical comparison",
        "",
        "| Backend | Complete | Reached queries | Reached goals | Stalls | Raw cost violations | Solve P50/P95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for backend in backends:
        rows, latency = [], []
        for case in cases:
            path = folder / backend / case["id"]
            if not (path / "report.json").exists():
                continue
            rows.append(json.loads((path / "report.json").read_text()))
            with np.load(path / "trajectory.npz") as archive:
                latency.extend(archive["latency_ms"].tolist())
        if not rows:
            continue
        result = dict(
            completed=len(rows),
            reached_queries=sum(r["reason"] == "all_goals_stopped" for r in rows),
            reached_goals=sum(r["reached"] for r in rows),
            goals=sum(r["goals"] for r in rows),
            stalls=sum(r["reason"] in ("no_goal_progress", "goal_timeout") for r in rows),
            raw_cost_violations=sum(r["raw_cost_violations"] for r in rows),
            solve_ms=dict(p50=float(np.median(latency)), p95=float(np.percentile(latency, 95))),
            maximum_speed=max(r["max_speed"] for r in rows),
            maximum_acceleration=max(r["max_acceleration"] for r in rows),
            maximum_jerk=max(r["max_jerk"] for r in rows),
            failures=[
                dict(id=r["id"], reason=r["reason"]) for r in rows if r["reason"] != "all_goals_stopped"
            ],
            maximum_route_p95=max(r["solve_ms"]["p95"] for r in rows),
            raw_cost_integral=sum(r["raw_cost_integral"] for r in rows),
            motion_seconds=sum(r["simulated_seconds"] for r in rows),
        )
        report["backends"][backend] = result
        lines.append(
            f'| {backend} | {len(rows)}/{len(cases)} | {result["reached_queries"]} | {result["reached_goals"]}/{result["goals"]} | {result["stalls"]} | {result["raw_cost_violations"]} | {result["solve_ms"]["p50"]:.1f}/{result["solve_ms"]["p95"]:.1f} |'
        )
    report["complete"] = len(report["backends"]) == len(backends) and all(
        r["completed"] == len(cases) for r in report["backends"].values()
    )
    common = [
        case["id"]
        for case in cases
        if all(
            (p := folder / b / case["id"] / "report.json").exists()
            and json.loads(p.read_text())["reason"] == "all_goals_stopped"
            for b in backends
        )
    ]
    report["common_success"] = dict(cases=common, backends={})
    lines.extend(
        [
            "",
            "Raw cost integrals and completion time are compared only on queries completed by all backends.",
            "",
            "| Common-success subset | Queries | Numerical seconds | Raw cost integral |",
            "|---|---:|---:|---:|",
        ]
    )
    for backend in backends:
        rows = [json.loads((folder / backend / name / "report.json").read_text()) for name in common]
        metric = dict(
            queries=len(rows),
            numerical_seconds=sum(r["simulated_seconds"] for r in rows),
            raw_cost_integral=sum(r["raw_cost_integral"] for r in rows),
        )
        report["common_success"]["backends"][backend] = metric
        lines.append(
            f'| {backend} | {len(rows)} | {metric["numerical_seconds"]:.1f} | {metric["raw_cost_integral"]:.3f} |'
        )
    (folder / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    (folder / "comparison.md").write_text("\n".join(lines) + "\n")
    if not plots:
        return report
    for case in cases:
        present = [b for b in backends if (folder / b / case["id"] / "report.json").exists()]
        if len(present) < 2:
            continue
        with np.load(case["map"]) as archive:
            cost, origin = archive["plane_cost"], archive["origin"][:2]
        goals = np.asarray(case["goals"])
        paths, rows = [], []
        for backend in present:
            base = folder / backend / case["id"]
            with np.load(base / "trajectory.npz") as archive:
                paths.append({k: archive[k] for k in archive.files})
            rows.append(json.loads((base / "report.json").read_text()))
        xy = np.vstack([p["position"][:, :2] for p in paths] + [goals[:, :2]])
        lo, hi = xy.min(0) - 0.8, xy.max(0) + 0.8
        fig, axes = plt.subplots(
            2,
            len(present),
            figsize=(5 * len(present), 8),
            squeeze=False,
            layout="constrained",
            gridspec_kw={"height_ratios": [2, 1]},
        )
        for i, (backend, trajectory, row) in enumerate(zip(present, paths, rows)):
            ax, speed = axes[:, i]
            extent = [
                origin[0] - 0.05,
                origin[0] + cost.shape[0] * 0.1 - 0.05,
                origin[1] - 0.05,
                origin[1] + cost.shape[1] * 0.1 - 0.05,
            ]
            ax.imshow(cost.T, origin="lower", extent=extent, cmap="RdYlGn_r", vmin=0, vmax=1)
            ax.plot(trajectory["position"][:, 0], trajectory["position"][:, 1], color="#115fc0", lw=2)
            ax.scatter(goals[:, 0], goals[:, 1], marker="*", color="#211342", s=60)
            ax.scatter(*trajectory["position"][0, :2], marker="s", color="black", s=25)
            ax.set(
                xlim=(lo[0], hi[0]),
                ylim=(lo[1], hi[1]),
                aspect="equal",
                xlabel="world X (m)",
                ylabel="world Y (m)",
                title=f'{backend}\n{row["reached"]}/{row["goals"]} reached | P95 {row["solve_ms"]["p95"]:.1f}ms',
            )
            speed.plot(trajectory["time"], trajectory["command"][:, 0], label="vx")
            speed.plot(trajectory["time"], trajectory["command"][:, 1], label="vy")
            speed.plot(
                trajectory["time"], np.linalg.norm(trajectory["velocity"], axis=1), color="gray", label="|v|"
            )
            speed.set(xlabel="numerical time (s)", ylabel="velocity (m/s)", ylim=(-0.85, 0.85))
            speed.legend(fontsize=8, ncol=3)
        fig.suptitle(f'{case["id"]} | identical goals, frozen model, fixed Z')
        fig.savefig(folder / f'compare_{case["id"]}.png', dpi=125)
        plt.close(fig)
    return report


def main():
    """命令行入口：生成报告。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(build(args.folder, not args.summary_only), indent=2))


if __name__ == "__main__":
    main()
