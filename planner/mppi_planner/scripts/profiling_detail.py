"""Exclusive timing ledgers and source-preserving offline section probes.

This module is used only by profile_runtime. It never starts a ROS node.
"""

import ast
import csv
from functools import update_wrapper
import inspect
import json
import textwrap

import numpy as np

from .profile_stats import get, read_rows, stats


def split_sections(probe, owner, name, sections, *, loop_sections=None):
    """Time unchanged statements in an offline copy, retaining original lines."""
    original = getattr(owner, name)
    source_lines, first = inspect.getsourcelines(original)
    source = textwrap.dedent("".join(source_lines))
    tree = ast.parse(source)
    function = tree.body[0]
    function.decorator_list = []
    filename = inspect.getsourcefile(original)

    def boundaries(specs):
        """根据源码片段计算分段边界。"""
        cursor = 0
        found = []
        for label, anchor in specs:
            matches = [
                i
                for i, line in enumerate(source.splitlines())
                if i >= cursor and line.lstrip().startswith(anchor)
            ]
            if not matches:
                raise ValueError(f"Missing timing anchor {owner.__name__}.{name}: {anchor}")
            line = matches[0] + 1
            cursor = line
            found.append((line, label))
            probe.sources[label] = dict(
                file=filename, line=first + line - 1, function=f"{owner.__name__}.{name}", start=anchor
            )
        return found

    def grouped(body, cuts):
        """按边界把函数体切成分段。"""
        chunks = []
        for statement in body:
            label = next((label for line, label in reversed(cuts) if statement.lineno >= line), None)
            if chunks and chunks[-1][0] == label:
                chunks[-1][1].append(statement)
            else:
                chunks.append((label, [statement]))
        result = []
        for label, statements in chunks:
            if label is None:
                result.extend(statements)
                continue
            context = ast.Call(
                func=ast.Attribute(
                    value=ast.Name(id="__timing_probe", ctx=ast.Load()), attr="section", ctx=ast.Load()
                ),
                args=[ast.Constant(label)],
                keywords=[],
            )
            block = ast.With(items=[ast.withitem(context_expr=context)], body=statements)
            probe.sources[label].update(
                end_line=first + statements[-1].end_lineno - 1,
                boundary="before first statement -> after last statement or return",
            )
            result.append(ast.copy_location(block, statements[0]))
        return result

    cuts = boundaries(sections)
    if loop_sections:
        loop = next(
            s for s in function.body if isinstance(s, ast.For) and ast.unparse(s.target) == "iteration"
        )
        loop.body = grouped(loop.body, boundaries(loop_sections))
    function.body = grouped(function.body, cuts)
    ast.fix_missing_locations(tree)
    ast.increment_lineno(tree, first - 1)
    scope = dict(original.__globals__, __timing_probe=probe)
    exec(compile(tree, filename, "exec"), scope)
    replacement = update_wrapper(scope[name], original)
    probe.undo.append((owner, name, inspect.getattr_static(owner, name), name in vars(owner)))
    setattr(owner, name, replacement)


# A node is (stable ID, display name, recorded key, children). Parent times
# are reference totals. Only leaf/self time participates in additive budgets.
def node(name, label, key=None, children=()):
    """构造分阶段耗时树节点。"""
    return dict(name=name, label=label, key=key, children=list(children))


CONTROL = node(
    "cost_to_command",
    "cost 回调开始 → 速度发布",
    "cost_to_cmd_ms",
    [
        node("cost_callback", "cost 回调与数组保存", "cost_callback_ms"),
        node("old_worker_wait", "等待上一任务结束", "waiting_old_worker_ms"),
        node("old_response_wait", "等待主线程领取上一结果", "waiting_old_reap_ms"),
        node("submit_wait", "可提交 → 实际提交的调度等待", "ready_to_submit_ms"),
        node("thread_dispatch", "线程池派发等待", "thread_dispatch_ms"),
        node("worker_roundtrip", "worker 往返，含计算", "worker_roundtrip_ms"),
        node("response_decode", "worker JSON 响应解码", "worker_response_decode_ms"),
        node("return_wait_tick", "响应完成 → 下一 tick", "worker_done_to_tick_ms"),
        node("tick_to_command", "tick 内检查与速度发布", "tick_to_cmd_ms"),
    ],
)

COST = node(
    "scan_to_cost",
    "最新 cloud 回调 → cost 发布",
    "latency.latest_scan_to_publish_s",
    [
        node("scan_ingest", "最新点云入图", "latency.latest_scan_ingest_s"),
        node("scan_wait", "入图后等待快照", "latency.latest_scan_wait_to_snapshot_s"),
        node(
            "snapshot",
            "地图快照",
            "latency.snapshot_s",
            [
                node("context_copy", "上下文复制", "context_copy_s"),
                node("query_extract", "查询点提取", "query_extract_s"),
            ],
        ),
        node("snapshot_submit", "快照就绪 → 推理提交", "latency.snapshot_to_submit_s"),
        node(
            "pipeline",
            "推理提交 → 结果完成",
            "latency.submit_to_result_s",
            [
                node(
                    "knn",
                    "KNN 过滤总计",
                    "knn_filter.filter_s",
                    [
                        node("knn_index", "KNN 索引构造", "knn_filter.statistics_timing.index_s"),
                        node("knn_query", "KNN 邻居查询", "knn_filter.statistics_timing.knn_s"),
                        node("knn_features", "邻域统计特征", "knn_filter.statistics_timing.feature_s"),
                        node(
                            "knn_small_radius",
                            "小半径邻居计数",
                            "knn_filter.statistics_timing.small_radius_s",
                        ),
                        node(
                            "knn_large_radius",
                            "大半径邻居计数",
                            "knn_filter.statistics_timing.large_radius_s",
                        ),
                        node("knn_decision", "过滤判定", "knn_filter.statistics_timing.decision_s"),
                    ],
                ),
                node("input_write", "推理输入文件保存", "transport_timing.input_write_s"),
                node(
                    "cost_worker",
                    "cost worker 往返",
                    "transport_timing.worker_roundtrip_s",
                    [
                        node(
                            "prediction",
                            "预测器总计",
                            "timing.total_s",
                            [
                                node("voxel", "代表点体素化", "timing.voxel_s"),
                                node("correspondence", "原始点与代表点对应", "timing.correspondence_s"),
                                node("grouping", "块与上下文分组", "timing.grouping_s"),
                                node("ptv3", "PTv3 特征与映射", "timing.encoding_s"),
                                node("cost_head", "cost head", "timing.head_s"),
                                node("stitching", "预测拼接", "timing.stitching_s"),
                            ],
                        )
                    ],
                ),
                node("output_read", "推理结果文件读取", "transport_timing.output_read_s"),
            ],
        ),
        node("result_publish", "结果完成 → cost 发布", "latency.result_to_publish_s"),
    ],
)

ENGLISH = dict(
    cost_callback="Cost callback",
    old_worker_wait="Wait previous worker",
    old_response_wait="Wait previous response reap",
    submit_wait="Scheduling before submit",
    thread_dispatch="Thread dispatch",
    worker_roundtrip="Worker round trip",
    response_decode="JSON response decode",
    return_wait_tick="Response -> next tick",
    tick_to_command="Gate / command publish",
    scan_ingest="Cloud ingestion",
    scan_wait="Wait for snapshot",
    context_copy="Context copy",
    query_extract="Query extraction",
    snapshot__self="Snapshot remainder",
    snapshot_submit="Snapshot -> submit",
    knn_index="KNN build index",
    knn_query="KNN query",
    knn_features="KNN statistics",
    knn_small_radius="Radius query",
    knn_large_radius="Large radius query",
    knn_decision="Filter decision",
    knn__self="Filter mapping / wrapper",
    input_write="Write inference input",
    voxel="Representative voxels",
    correspondence="Point correspondence",
    grouping="Context grouping",
    ptv3="PTv3 feature extraction",
    cost_head="Cost head",
    stitching="Cost stitching",
    prediction__self="Prediction remainder",
    cost_worker__self="Cost worker protocol",
    output_read="Read inference output",
    pipeline__self="Pipeline remainder",
    result_publish="Result -> cost publication",
    scan_to_cost__self="Timestamp remainder",
    edge_deduplication="Deduplicate edges",
    edge_sample_kdtree="Edge-sample KD-tree",
    node_kdtree="Node KD-tree",
    native_vst_initialize="Native VST initialization",
    risk_query="Risk network query",
    risk_encode="Risk encoder",
    control_projection="Control / jerk projection",
    curved_seeds="Curved control seeds",
    tomogram_projection="Tomogram projection",
    surface_graph="Sparse surface graph",
    final_selection="Selection bookkeeping",
    noise_sample_project="Noise / sample assembly",
    trajectory_score="Score arithmetic",
    motion_cost_validity="Dynamics constraint checks",
    goal_field_lookup="Cost-field interpolation",
    raw_cost_lookup="Raw-cost lookup",
    group_weight_update="MPPI weighted update",
    direction_seeds="Direction seed generation",
)


def csv_rows(path, rows):
    """把明细行写入 CSV。"""
    if not rows:
        return
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def recorded_budget(rows, tree, scale):
    """核对分段计时与总预算。"""
    ledger, leaves = [], {}

    def visit(spec, path="", parent=None):
        """递归汇总计时树并记录父路径。"""
        key = spec["name"]
        path = path + "/" + key if path else key
        values = np.asarray([get(r, spec["key"]) * scale for r in rows])
        child_values = [visit(c, path, key) for c in spec["children"]]
        own = values - sum(child_values) if child_values else values.copy()
        if own.min(initial=0) < -1e-5:
            raise ValueError(f"Overlapping recorded timers at {path}: residual {own.min()} ms")
        d = dict(
            path=path,
            parent=parent,
            stage=key,
            label=spec["label"],
            recorded_key=spec["key"],
            kind="parent_total" if child_values else "leaf",
            **stats(values),
            self_mean_ms=float(own.mean()),
            self_min_ms=float(own.min()),
        )
        ledger.append(d)
        if not child_values:
            leaves[path] = (spec["label"], own)
        elif np.max(np.abs(own)) > 1e-5:
            leaves[path + "__self"] = (spec["label"] + "：未细分余项", own)
        return values

    total = visit(tree)
    leaf_sum = sum(v for _, v in leaves.values())
    error = float(np.max(np.abs(total - leaf_sum)))
    assert error < 1e-5, error
    leaf_rows = [
        dict(
            path=k,
            stage=k.split("/")[-1],
            label=label,
            **stats(values),
            share=float(values.sum() / total.sum()),
        )
        for k, (label, values) in leaves.items()
    ]
    return dict(total=stats(total), hierarchy=ledger, leaves=leaf_rows, max_sum_error_ms=error), {
        key: values.tolist() for key, (_, values) in leaves.items()
    }


def summarize_paths(samples, mode):
    """按调用路径汇总样本统计。"""
    rows = [r for r in samples if r["mode"] == mode]
    paths = sorted({p for r in rows for p in r["paths"]})
    sources = {k: v for r in rows for k, v in r["sources"].items()}
    root = np.asarray([r["worker_ms"] for r in rows])
    result = []
    for path in paths:
        inclusive = [r["paths"].get(path, {}).get("inclusive_ms", 0.0) for r in rows]
        exclusive = [r["paths"].get(path, {}).get("exclusive_ms", 0.0) for r in rows]
        name = path.split("/")[-1]
        result.append(
            dict(
                path=path,
                parent=path.rpartition("/")[0],
                stage=name,
                inclusive_mean_ms=stats(inclusive)["mean_ms"],
                **stats(exclusive),
                share=sum(exclusive) / root.sum(),
                calls=sum(r["paths"].get(path, {}).get("calls", 0) for r in rows),
                source=sources.get(name),
            )
        )
    errors = [abs(r["worker_ms"] - sum(p["exclusive_ms"] for p in r["paths"].values())) for r in rows]
    assert max(errors) < 1e-5
    baseline = {r["case"]: r.get("uninstrumented_ms", []) for r in rows}
    return dict(
        total=stats(root),
        paths=result,
        max_sum_error_ms=max(errors),
        uninstrumented_reference=stats([v for values in baseline.values() for v in values]),
    )


def source_link(source):
    """生成源码位置的可点击链接文本。"""
    if not source or not source.get("file"):
        return ""
    name = source.get("function", "source")
    if source.get("end_line"):
        name += f' L{source["line"]}-{source["end_line"]}'
    return f'[{name}]({source["file"]}:{source["line"]})'


def write_details(run, output, report, *, plots=True):
    """写出分阶段耗时明细报告。"""
    controls = read_rows(run / "mppi/control_latency.jsonl")
    cuts = [
        i for i in range(1, len(controls)) if controls[i]["cost_version"] < controls[i - 1]["cost_version"]
    ]
    controls = controls[cuts[-1] :] if cuts else controls
    costs = [
        r
        for r in read_rows(run / "cost/local/prediction_history.jsonl")
        if r.get("latency", {}).get("published")
    ]
    control, control_samples = recorded_budget(controls, CONTROL, 1.0)
    cost, cost_samples = recorded_budget(costs, COST, 1000.0)
    detail = dict(run=str(run), control=control, cost=cost, replay={})
    for group, budget, samples in [("control", control, control_samples), ("cost", cost, cost_samples)]:
        csv_rows(output / f"{group}_hierarchy.csv", budget["hierarchy"])
        csv_rows(output / f"{group}_exclusive.csv", budget["leaves"])
        csv_rows(
            output / f"{group}_ledger_samples.csv",
            [
                dict(sample=i, **{k: v[i] for k, v in samples.items()})
                for i in range(len(next(iter(samples.values()))))
            ],
        )
    samples = read_rows(output / "replay_samples.jsonl") if report.get("replay") else []
    if samples:
        for mode in ("fresh_map", "cached_map"):
            group = summarize_paths(samples, mode)
            detail["replay"][mode] = group
            csv_rows(output / f"worker_{mode}_calltree.csv", group["paths"])
            tree = [
                "inclusive_ms  self_ms  calls  call path",
                "Parent inclusive time is reference only. Add self times, not inclusive times.",
            ]
            for row in group["paths"]:
                tree.append(
                    f'{row["inclusive_mean_ms"]:12.3f} {row["mean_ms"]:8.3f} {row["calls"]:6d}  '
                    + "  " * row["path"].count("/")
                    + row["stage"]
                )
            (output / f"worker_{mode}_tree.txt").write_text("\n".join(tree) + "\n")
    (output / "detailed_report.json").write_text(json.dumps(detail, indent=2))
    lines = [
        "# 不重叠的分阶段耗时账本",
        "",
        "单位：主机墙钟 ms。均值可加总，P50/P95 仅表示各项分布，不能相加。",
        "每个父项的包含总时间只作参照。独占项已扣掉直接子项，调用路径区分同一函数在不同阶段的用途。",
        "在线控制、在线 cost 和离线 worker 是三个独立统计范围，不拼成一次端到端测量。",
        "",
        f"运行目录：{run.resolve()}",
        "",
    ]
    links = [
        (output / "publication_report.md", "发布语句独立拆分"),
        (output / "worker_fresh_map_tree.txt", "新地图调用树"),
        (output / "worker_cached_map_tree.txt", "缓存调用树"),
    ]
    lines += [" · ".join(f"[{label}]({path.resolve()})" for path, label in links if path.exists()), ""]
    for title, budget in [("在线 cost 回调 → 速度发布", control), ("在线最新 cloud 回调 → cost 发布", cost)]:
        total = budget["total"]
        lines += [
            f"## {title}",
            "",
            f'样本 {total["samples"]}。总计均值 **{total["mean_ms"]:.3f}**，P50/P95 **{total["p50_ms"]:.3f}/{total["p95_ms"]:.3f}**。',
            "",
            "| 独占分项 | 均值 | P50 | P95 | 占总均值 |",
            "|---|---:|---:|---:|---:|",
        ]
        for item in sorted(budget["leaves"], key=lambda d: -d["mean_ms"]):
            lines.append(
                f'| {item["label"]} | {item["mean_ms"]:.3f} | {item["p50_ms"]:.3f} | {item["p95_ms"]:.3f} | {item["share"]:.2%} |'
            )
        lines += [
            "",
            f'逐样本加总最大误差 {budget["max_sum_error_ms"]:.3g} ms。完整父子关系见对应 hierarchy.csv，原始每次账本见 ledger_samples.csv。',
            "",
        ]
    lines += [
        "## 在线计时边界与余项",
        "",
        "- control 的起止时间在 [cost_control_timing]("
        + str(run.resolve().parents[2] / "planner/mppi_planner/plan_manage/gazebo.py")
        + ":41) 中记录，旧任务等待和主线程领取等待分别列出。",
        "- cost 的 snapshot 总计包含上下文复制与查询点提取。pipeline 总计包含 KNN、文件传输及预测器。原日志的 statistics.total_s、pipeline_s 不再重复作为独占项。",
        "- “未细分余项”是父时间减去已知子时间，可能包含签名、拷贝、协议、调度或轮询。它不是一个已定位的单函数热点。",
        "- cost→速度的 worker 往返内部没有足够在线时间戳。下面用同一保存输入离线拆解，不能把离线分项替换成该在线样本的子项。",
        "- encoding_s 仍是 PTv3 特征获取整体。历史记录没有编码器/解码器分别计时，不能从日志反推。",
        "",
    ]
    for mode, group in detail["replay"].items():
        total = group["total"]
        baseline = group["uninstrumented_reference"]
        lines += [
            f"## 离线 worker：{mode}",
            "",
            f'总均值 {total["mean_ms"]:.3f}，P50/P95 {total["p50_ms"]:.3f}/{total["p95_ms"]:.3f}。',
            (
                f'另做 {baseline["samples"]} 次未加细粒度探针的参考测量，均值 {baseline["mean_ms"]:.3f} ms。'
                "两组顺序运行，差值含运行波动，不能当作探针纯开销。比较性能请使用同一探针口径。"
                if baseline.get("samples")
                else ""
            ),
            "表内只列独占时间。相同函数按调用位置分开，省略低于 0.03 ms 的行，CSV 保留所有行。",
            "",
            "| 调用路径 | 独占均值 | P50 | P95 | 占比 | 源码边界 |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for item in sorted(group["paths"], key=lambda d: -d["mean_ms"]):
            if item["mean_ms"] < 0.03:
                continue
            lines.append(
                f'| `{item["path"]}` | {item["mean_ms"]:.3f} | {item["p50_ms"]:.3f} | {item["p95_ms"]:.3f} | {item["share"]:.2%} | {source_link(item["source"])} |'
            )
        lines += ["", f'全表逐样本独占加总误差 ≤ {group["max_sum_error_ms"]:.3g} ms。', ""]
    if samples:
        lines += [
            f"新地图/缓存快照共 {len(samples)} 次与未加计时版本比较，状态、指令、候选数量、局部目标和预测轨迹一致。",
            "固定 odom/goal 和热启动复位，无 Gazebo/LIO/GPU 并发负载。包装及分区计时的 Python 开销计入父项独占余量。源码 AST 只在离线进程内插入计时区间，不修改生产文件。",
            "",
        ]
    (output / "detailed_report.md").write_text("\n".join(lines) + "\n")
    (output / "report.md").write_text("\n".join(lines) + "\n")
    if plots:
        draw_details(detail, output)
    return detail


def draw_details(detail, output):
    """绘制分阶段耗时明细图。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("Recorded control: callback -> command", detail["control"]["leaves"], detail["control"]["total"]),
        ("Recorded cost: latest cloud -> cost", detail["cost"]["leaves"], detail["cost"]["total"]),
    ]
    for mode, group in detail["replay"].items():
        # Combine the same named self time solely for the compact plot.
        names = sorted({r["stage"] for r in group["paths"]})
        rows = [
            dict(stage=name, mean_ms=sum(r["mean_ms"] for r in group["paths"] if r["stage"] == name))
            for name in names
        ]
        panels.append((f"Offline worker: {mode}", rows, group["total"]))
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), layout="constrained")
    for ax, panel in zip(axes.ravel(), panels):
        title, rows, total = panel
        ranked = sorted(rows, key=lambda d: -d["mean_ms"])
        shown = ranked[:11]
        if len(ranked) > 11:
            shown.append(dict(stage="Other exclusive stages", mean_ms=sum(r["mean_ms"] for r in ranked[11:])))
        y = np.arange(len(shown))
        means = [r["mean_ms"] for r in shown]
        ax.barh(y, means, color=plt.cm.viridis(np.linspace(0.2, 0.8, len(shown))))
        ax.set_yticks(y, [ENGLISH.get(r["stage"], r["stage"].replace("_", " ")) for r in shown])
        ax.invert_yaxis()
        for pos, value in zip(y, means):
            ax.text(
                value + max(means) * 0.015,
                pos,
                f'{value:.2f} ms  ({value/total["mean_ms"]:.1%})',
                va="center",
                fontsize=8,
            )
        ax.set_xlim(0, max(means) * 1.5)
        ax.set(
            xlabel="Exclusive mean wall time (ms)",
            title=f'{title}\nSUM = {sum(means):.2f} ms | P50/P95 total = {total["p50_ms"]:.1f}/{total["p95_ms"]:.1f}',
        )
        ax.grid(axis="x", alpha=0.2)
    for ax in axes.ravel()[len(panels) :]:
        ax.axis("off")
    fig.suptitle("Disjoint timing budgets | each panel sums to its own mean total", fontsize=15)
    fig.savefig(output / "detailed_breakdown.png", dpi=160)
    plt.close(fig)
