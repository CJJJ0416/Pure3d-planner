"""离线重放 gazebo.tick 的消息构造与 CDR 序列化，不建立 ROS 节点。

Usage: /usr/bin/python3 -m planner.mppi_planner.scripts.profile_publication --output <profile folder>
需要先 source /opt/ros/humble/setup.bash，输入为 publication_fixture.json。
"""

import argparse
import ast
import json
from pathlib import Path
from time import monotonic, perf_counter
from types import SimpleNamespace

import numpy as np
from geometry_msgs.msg import Point, Pose
from std_msgs.msg import Header, String, ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray
from builtin_interfaces.msg import Time
from rclpy.serialization import serialize_message

from common.paths import ROOT
from common.visualization.planner_messages import path_message
from .profile_stats import stats
from .profiling_detail import csv_rows


def publication_blocks():
    """从 gazebo.py 解析发布阶段边界。"""
    path = ROOT / "planner/mppi_planner/plan_manage/gazebo.py"
    source = path.read_text()
    tree = ast.parse(source)
    run = next(f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "run")
    tick = next(f for f in run.body if isinstance(f, ast.FunctionDef) and f.name == "tick")
    cuts = [
        ("prediction", "header = Header"),
        ("execution", "executing ="),
        ("local_goal", "local_marker ="),
        ("selected_path", "trajectory = Marker"),
        ("history_trace", "if values is not None:"),
        ("spatial_markers", "proposals ="),
        ("mppi_markers", "for i, candidate"),
        ("start_exemption", "exemption ="),
        ("hud", 'if observed["paused"]:'),
        ("candidates_cdr", "candidate_pub.publish"),
        ("candidates_copy_cdr", "light_candidates_pub.publish"),
        ("status", "status = dict"),
    ]
    start = next(
        i for i, s in enumerate(tick.body) if (ast.get_source_segment(source, s) or "").startswith(cuts[0][1])
    )
    stop = next(
        i + 1
        for i, s in enumerate(tick.body)
        if (ast.get_source_segment(source, s) or "").startswith("status_pub.publish")
    )
    body = tick.body[start:stop]
    groups = []
    cursor = 0
    for label, anchor in cuts:
        i = next(
            i
            for i, s in enumerate(body)
            if i >= cursor and (ast.get_source_segment(source, s) or "").startswith(anchor)
        )
        groups.append((i, label))
        cursor = i + 1
    compiled = []
    for j, (i, label) in enumerate(groups):
        end = groups[j + 1][0] if j + 1 < len(groups) else len(body)
        module = ast.Module(body=body[i:end], type_ignores=[])
        compiled.append(
            (
                label,
                compile(module, str(path), "exec"),
                dict(file=str(path), start_line=body[i].lineno, end_line=body[end - 1].end_lineno),
            )
        )
    return compiled


class Publisher:
    """CDR only. No DDS, subscribers or RViz process."""

    def __init__(self, name, sink):
        self.name, self.sink = name, sink

    def publish(self, msg):
        """计时一次发布并累计各阶段耗时。"""
        began = perf_counter()
        data = serialize_message(msg)
        self.sink.append(dict(publisher=self.name, ms=(perf_counter() - began) * 1000, bytes=len(data)))


def pose(xyz):
    """构造基准测试使用的 ROS Pose。"""
    p = Pose()
    p.position.x, p.position.y, p.position.z = map(float, xyz)
    p.orientation.w = 1.0
    return p


def benchmark(output, repeats):
    """重复运行发布基准并汇总统计。"""
    fixture = json.loads((output / "publication_fixture.json").read_text())
    row, result, trace = fixture["row"], fixture["result"], fixture["trace"]
    blocks = publication_blocks()
    clock = SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: Time(sec=1)))
    node = SimpleNamespace(get_clock=lambda: clock, count_publishers=lambda topic: 1)
    samples = []
    # The recorded trace is sampled at journal frequency, not the original 20Hz.
    lengths = sorted(set([1, max(1, len(trace) // 4), max(1, len(trace) // 2), len(trace)]))
    for length in lengths:
        for iteration in range(repeats + 2):
            sink = []
            values = dict(row["odom"])
            values["position"] = trace[length - 1]
            scope = dict(
                # Names consumed by the recorded publication statements are
                # explicit, instead of inheriting every global in this tool.
                np=np,
                json=json,
                monotonic=monotonic,
                Point=Point,
                Header=Header,
                String=String,
                ColorRGBA=ColorRGBA,
                Marker=Marker,
                MarkerArray=MarkerArray,
                path_message=path_message,
                pose=pose,
                node=node,
                values=values,
                result=result,
                goal=row["goal"],
                version=row["version"],
                current=np.asarray(result["command"]),
                trace=[p[:] for p in trace[:length]],
                observed=dict(paused=False, cost_frame="world", cost_version=1710, enabled=True),
                args=SimpleNamespace(cost_limit=0.8),
                phase="optimized",
                gate="publish_result",
                latencies=[100.0] * 500,
                reference_options=SimpleNamespace(
                    reference_mode="global_path", global_path_topic="/pct_path"
                ),
                reference=SimpleNamespace(version=row["processed_reference_version"]),
                reference_file="recorded.npy",
                reference_error=None,
                cost_fresh=True,
                future=None,
                sim=row["sim_time"],
                result_wall=monotonic(),
                last_goal=row["goal"],
                ready=dict(epoch=30),
                odom=SimpleNamespace(
                    twist=SimpleNamespace(twist=SimpleNamespace(linear=SimpleNamespace(x=0.0, y=0.0)))
                ),
            )
            for name in [
                "path_pub",
                "execution_pub",
                "local_goal_pub",
                "light_trajectory_pub",
                "trace_pub",
                "state_pub",
                "candidate_pub",
                "light_candidates_pub",
                "status_pub",
            ]:
                scope[name] = Publisher(name, sink)
            for label, code, source in blocks:
                before = len(sink)
                began = perf_counter()
                exec(code, scope)
                duration = (perf_counter() - began) * 1000
                publications = sink[before:]
                cdr = sum(d["ms"] for d in publications)
                if iteration >= 2:
                    samples.append(
                        dict(
                            trace_points=length,
                            iteration=iteration - 2,
                            stage=label,
                            construction_ms=duration - cdr,
                            cdr_ms=cdr,
                            total_ms=duration,
                            serialized_bytes=sum(d["bytes"] for d in publications),
                            source=source,
                        )
                    )
    csv_rows(output / "publication_samples.csv", samples)
    summary = []
    for length in lengths:
        for label, _, source in blocks:
            rows = [r for r in samples if r["trace_points"] == length and r["stage"] == label]
            summary.append(
                dict(
                    trace_points=length,
                    stage=label,
                    source=source,
                    construction=stats([r["construction_ms"] for r in rows]),
                    cdr=stats([r["cdr_ms"] for r in rows]),
                    total=stats([r["total_ms"] for r in rows]),
                    serialized_bytes=rows[0]["serialized_bytes"],
                )
            )
    (output / "publication_report.json").write_text(
        json.dumps(
            dict(
                scope="offline exact production statements + CDR, excludes DDS, RViz, concurrency, trace reconstruction at journal frequency",
                rows=summary,
            ),
            indent=2,
        )
    )
    csv_rows(
        output / "publication_summary.csv",
        [
            dict(
                trace_points=r["trace_points"],
                stage=r["stage"],
                construction_mean_ms=r["construction"]["mean_ms"],
                cdr_mean_ms=r["cdr"]["mean_ms"],
                total_mean_ms=r["total"]["mean_ms"],
                total_p50_ms=r["total"]["p50_ms"],
                total_p95_ms=r["total"]["p95_ms"],
                serialized_bytes=r["serialized_bytes"],
                **r["source"],
            )
            for r in summary
        ],
    )
    lines = [
        "# 发布开销离线拆分",
        "",
        "直接执行当前 gazebo.tick 原语句，以 CDR 序列化替代 publish。未创建节点，无 DDS、RViz 渲染或在线并发负载。",
        "历史轨迹由 10Hz 日志位置按原 2cm 阈值重建，不等同于当时 20Hz 的完整 trace。此表解释构造成本随点数增长，不能替代在线发布总耗时。",
        "",
        f"完整重建轨迹 {len(trace)} 点，每个长度测量 {repeats} 次，另有 2 次预热。",
        "",
        "| 分项 | 消息构造均值 ms | CDR 均值 ms | 总计 P50/P95 ms | 源码 |",
        "|---|---:|---:|---:|---|",
    ]
    full = [r for r in summary if r["trace_points"] == len(trace)]
    for r in full:
        src = r["source"]
        lines.append(
            f'| {r["stage"]} | {r["construction"]["mean_ms"]:.3f} | {r["cdr"]["mean_ms"]:.3f} | {r["total"]["p50_ms"]:.3f}/{r["total"]["p95_ms"]:.3f} | [L{src["start_line"]}]({src["file"]}:{src["start_line"]}) |'
        )
    lines += [
        "",
        "| 历史 trace 点数 | trace 构造均值 | trace CDR 均值 | 全部发布语句均值 |",
        "|---:|---:|---:|---:|",
    ]
    for length in lengths:
        rows = [r for r in summary if r["trace_points"] == length]
        r = next(r for r in rows if r["stage"] == "history_trace")
        lines.append(
            f'| {length} | {r["construction"]["mean_ms"]:.3f} | {r["cdr"]["mean_ms"]:.3f} | {sum(r["total"]["mean_ms"] for r in rows):.3f} |'
        )
    (output / "publication_report.md").write_text("\n".join(lines) + "\n")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
    y = np.arange(len(full))
    build = [r["construction"]["mean_ms"] for r in full]
    cdr = [r["cdr"]["mean_ms"] for r in full]
    axes[0].barh(y, build, label="Construct message", color="#248c9e")
    axes[0].barh(y, cdr, left=build, label="CDR serialize", color="#e4a35a")
    axes[0].set_yticks(y, [r["stage"].replace("_", " ") for r in full])
    axes[0].invert_yaxis()
    axes[0].legend()
    axes[0].set(
        title=f"Exact publication statements | {len(trace)} trace points",
        xlabel="Exclusive mean wall time (ms)",
    )
    traces = [
        next(r for r in summary if r["trace_points"] == n and r["stage"] == "history_trace") for n in lengths
    ]
    axes[1].plot(lengths, [r["construction"]["mean_ms"] for r in traces], "o-", label="Trace construction")
    axes[1].plot(lengths, [r["cdr"]["mean_ms"] for r in traces], "o-", label="Trace CDR")
    axes[1].set(
        xlabel="Reconstructed history points",
        ylabel="Mean wall time (ms)",
        title="History path grows, other inputs fixed",
    )
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle("Offline message construction only | no DDS / RViz / concurrent simulation")
    fig.savefig(output / "publication_breakdown.png", dpi=160)
    plt.close(fig)
    print(json.dumps(dict(output=str(output / "publication_report.md"), trace_points=len(trace))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=12)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    benchmark(args.output, args.repeats)
