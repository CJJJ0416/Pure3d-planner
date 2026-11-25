"""统计已有在线日志，并复算保存快照的分阶段耗时，不发布控制、不训练。

Usage: python3 -m planner.mppi_planner.scripts.profile_runtime --run <run> --output <output>
使用包含 Torch 的 pure3d-ptv3 环境。可加 --logs-only 只分析在线记录。
"""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import cProfile
import csv
from functools import wraps
import inspect
import io
import json
from pathlib import Path
import pstats
from time import perf_counter

import numpy as np

from common.paths import ROOT
from .profile_stats import get, read_rows, stats, summarize






class TimedCalls:
    """Exclusive times are disjoint, including nested calls and Python overhead."""

    def __init__(self):
        self.stack = []
        self.samples = defaultdict(lambda: dict(inclusive_ms=0.0, exclusive_ms=0.0, calls=0))
        self.paths = defaultdict(lambda: dict(inclusive_ms=0.0, exclusive_ms=0.0, calls=0))
        self.sources = {}
        self.undo = []

    @contextmanager
    def section(self, label):
        """记录当前计时区间的进入/退出耗时。"""
        path = "/".join([d["label"] for d in self.stack] + [label])
        frame = dict(children=0.0, label=label)
        self.stack.append(frame)
        began = perf_counter()
        try:
            yield
        finally:
            duration = 1000 * (perf_counter() - began)
            self.stack.pop()
            for result in (self.samples[label], self.paths[path]):
                result["inclusive_ms"] += duration
                result["exclusive_ms"] += duration - frame["children"]
                result["calls"] += 1
            if self.stack:
                self.stack[-1]["children"] += duration

    def wrap(self, owner, name, label):
        """包装指定对象方法并插入计时区间。"""
        raw = inspect.getattr_static(owner, name)
        original = raw.__func__ if isinstance(raw, (classmethod, staticmethod)) else getattr(owner, name)
        try:
            lines, first = inspect.getsourcelines(original)
            self.sources[label] = dict(
                file=inspect.getsourcefile(original),
                line=first,
                end_line=first + len(lines) - 1,
                function=original.__qualname__,
                boundary="function entry -> return or exception",
            )
        except (TypeError, OSError):
            self.sources.setdefault(label, dict(function=str(original)))

        @wraps(original)
        def measured(*args, **kwargs):
            """在计时区间内调用原始方法。"""
            with self.section(label):
                return original(*args, **kwargs)

        replacement = (
            classmethod(measured)
            if isinstance(raw, classmethod)
            else (staticmethod(measured) if isinstance(raw, staticmethod) else measured)
        )
        self.undo.append((owner, name, raw, name in vars(owner)))
        setattr(owner, name, replacement)

    def reset(self):
        """清空计时栈与累计记录。"""
        assert not self.stack
        self.samples.clear()
        self.paths.clear()

    def close(self):
        """恢复所有被包装的方法。"""
        for owner, name, original, owned in reversed(self.undo):
            if owned:
                setattr(owner, name, original)
            else:
                delattr(owner, name)


@contextmanager
def instrument(worker):
    """对在线规划链路的关键方法插桩。"""
    from planner.mppi_planner.plan_env.live_scene import LiveScene
    from planner.mppi_planner.plan_env.observed_terrain import ObservedTerrain, ObservedTrajectoryField
    from planner.mppi_planner.plan_env.trajectory_field import VSTTrajectoryField
    from planner.mppi_planner.plan_env.start_access import CostNavStartAccess
    from planner.mppi_planner.path_searching.guides import SpatialGuides
    from planner.mppi_planner.path_searching.global_reference import GlobalReference
    import planner.mppi_planner.path_searching.guides as guides_module
    from planner.mppi_planner.mppi_opt.online_controller import OnlineCostMPPI
    from planner.mppi_planner.mppi_opt.controller import CostMPPI
    from planner.mppi_planner.plan_env.support_graph.surface import SparseSurfacePlanner
    from common.mapping.tomogram import Tomogram
    from planner.mppi_planner.plan_env.fields import Scene, GoalField
    from planner.mppi_planner.plan_env.distance_teacher import CostDistanceTeacher
    from planner.mppi_planner.plan_env.geodesic_teacher import NativeGeodesicTeacher
    from planner.mppi_planner.mppi_opt.braking import BrakingQP
    from .profiling_detail import split_sections
    import planner.mppi_planner.plan_env.fields as fields_module
    import planner.mppi_planner.plan_env.live_scene as live_module
    import planner.mppi_planner.plan_env.observed_terrain as observed_module

    probe = TimedCalls()
    targets = [
        (type(worker), "step", "worker_total"),
        (np, "load", "array_read"),
        (LiveScene, "__init__", "tomogram_map"),
        (Tomogram, "observed", "tomogram_projection"),
        (Scene, "_build_graph", "tomogram_native_graph"),
        (CostDistanceTeacher, "__init__", "teacher_kdtree"),
        (NativeGeodesicTeacher, "__init__", "native_vst_initialize"),
        (CostNavStartAccess, "update", "entry_update"),
        (ObservedTerrain, "load", "surface_map"),
        (SparseSurfacePlanner, "load_arrays", "surface_graph"),
        (SparseSurfacePlanner, "_build", "native_surface_build"),
        (VSTTrajectoryField, "__init__", "surface_query_index"),
        (ObservedTrajectoryField, "condition_from", "surface_condition"),
        (SpatialGuides, "update", "spatial_guides"),
        (guides_module, "spatial_query", "spatial_tree_search"),
        (LiveScene, "local_goal_field", "local_goal"),
        (LiveScene, "guided_goal_field", "guide_matching"),
        (Scene, "goal_field", "native_goal_field"),
        (LiveScene, "reachable_from", "native_reachability"),
        (GoalField, "__init__", "goal_field_index"),
        (GlobalReference, "target", "global_target"),
        (OnlineCostMPPI, "solve", "mppi_solve"),
        (CostMPPI, "solve", "mppi_base_solve"),
        (CostMPPI, "score", "trajectory_score"),
        (CostMPPI, "rollout", "motion_integration"),
        (CostMPPI, "project", "control_projection"),
        (CostMPPI, "validity", "motion_cost_validity"),
        (OnlineCostMPPI, "validity", "online_validity"),
        (CostMPPI, "sweep", "swept_cost"),
        (CostMPPI, "direction_seeds", "direction_seeds"),
        (OnlineCostMPPI, "direction_seeds", "online_seeds"),
        (CostMPPI, "brake_controls", "brake_controls"),
        (BrakingQP, "solve", "braking_qp"),
        (CostMPPI, "selected_step", "command_conversion"),
        (Scene, "patch", "risk_patch"),
        (Scene, "raw", "raw_cost_lookup"),
        (GoalField, "query", "goal_field_lookup"),
        (SpatialGuides, "select_paths", "spatial_diversity"),
        (SpatialGuides, "seed", "curved_seeds"),
        (type(worker.model), "encode", "risk_encode"),
        (type(worker.model), "query", "risk_query"),
        (fields_module, "dijkstra", "reverse_geodesic_search"),
        (live_module, "dijkstra", "forward_reachability_search"),
        (observed_module, "dijkstra", "surface_distance_search"),
    ]
    try:
        # Only the in-memory offline copy is rewritten. The production files and
        # expressions stay unchanged, and every response is compared below.
        split_sections(
            probe,
            VSTTrajectoryField,
            "__init__",
            [
                ("index_setup", "self.world ="),
                ("node_kdtree", "self.nodes ="),
                ("edge_deduplication", "directed ="),
                ("edge_geometry", "self.a ="),
                ("edge_sample_arrays", "samples ="),
                ("edge_sample_kdtree", "self.samples ="),
                ("reverse_graph", "self.samples_per_link ="),
            ],
        )
        split_sections(
            probe,
            Scene,
            "_build_graph",
            [
                ("native_graph_setup", "cfg="),
                ("native_graph_export", "edges=np.asarray"),
                ("native_graph_filter", "source,target=edges"),
                ("native_graph_sparse", "self.shape="),
            ],
        )
        split_sections(
            probe,
            CostMPPI,
            "solve",
            [
                ("solve_setup_brake", "began ="),
                ("patch_encode", "with torch.no_grad():"),
                ("initial_seed_assembly", "seeds, desired_yaw ="),
                ("sampling_iterations", "count ="),
                ("center_evaluation", "centers = self.project"),
                ("final_selection", "controls = np.concatenate"),
                ("response_assembly", 'timings["selection_ms"] +='),
            ],
            loop_sections=[
                ("noise_sample_project", "noise ="),
                ("sample_scoring", "batch = self.score"),
                ("sample_bookkeeping", "batches.append(batch)"),
                ("group_weight_update", "for group in range(options.groups):"),
            ],
        )
        for owner, name, label in targets:
            probe.wrap(owner, name, label)
        yield probe
    finally:
        probe.close()


def replay(run, output, repeats):
    """重放保存的输入并记录各阶段耗时。"""
    from planner.mppi_planner.plan_manage.physical_worker import PhysicalPlanner
    from common.planning.native_vst import native_log

    fixture = run / "tracking_diagnosis"
    history = read_rows(fixture / "execution.jsonl")
    cases = []
    for key in (431, 434, 1707, 1710):
        path = fixture / f"cost_{key}.npy"
        eligible = [
            d for d in history if d.get("processed_cost_version") == key and d.get("goal") is not None
        ]
        if not path.is_file() or not eligible:
            continue
        row = eligible[-1]
        ref = row["processed_reference_version"]
        reference = fixture / f"global_reference_{ref}.npy"
        if reference.is_file():
            cases.append((key, row, path, reference))
    if not cases:
        raise ValueError("No recorded replay fixtures found. Use --logs-only for log statistics.")
    samples = []
    behavioral_checks = 0
    for key, row, path, reference in cases:
        points = len(np.load(path, allow_pickle=False))
        for mode in ("fresh_map", "cached_map"):
            with native_log(output / "replay_native.log"):
                worker = PhysicalPlanner(output)
                worker.entry.terrain.access_state.completed = True
                request = dict(
                    state=dict(row["odom"], acceleration=[0.0, 0.0]),
                    goal=row["goal"],
                    version=row["version"],
                    time=row["sim_time"],
                    cost_path=str(path),
                    cost_version=1,
                    reference_mode="global_path",
                    reference_version=row["processed_reference_version"],
                    reference=dict(path=str(reference), version=row["processed_reference_version"]),
                    global_lookahead_m=3.0,
                )
                # Reference output without wrappers. Model loading is outside step timing.
                initial = worker.step(request)
                baseline_ms = []
                for iteration in range(3):
                    worker.previous_motion = None
                    worker.controller.reset(row["version"])
                    request["time"] += 0.1
                    request["cost_version"] = iteration + 2 if mode == "fresh_map" else 1
                    began = perf_counter()
                    worker.step(request)
                    baseline_ms.append(1000 * (perf_counter() - began))
                with instrument(worker) as probe:
                    for iteration in range(repeats):
                        probe.reset()
                        worker.previous_motion = None
                        worker.controller.reset(row["version"])
                        request["time"] += 0.1
                        request["cost_version"] = iteration + 2 if mode == "fresh_map" else 1
                        result = worker.step(request)
                        for field in (
                            "status",
                            "command",
                            "valid_samples",
                            "local_goal",
                            "guidance",
                            "predicted",
                        ):
                            if isinstance(result.get(field), list):
                                np.testing.assert_allclose(
                                    result[field], initial[field], rtol=0.0, atol=1e-10
                                )
                            else:
                                assert result.get(field) == initial.get(field), field
                        behavioral_checks += 1
                        stages = {name: dict(value) for name, value in probe.samples.items()}
                        paths = {name: dict(value) for name, value in probe.paths.items()}
                        total = stages["worker_total"]["inclusive_ms"]
                        exclusive = sum(d["exclusive_ms"] for d in stages.values())
                        assert abs(total - exclusive) < 0.001, (total, exclusive)
                        samples.append(
                            dict(
                                case=key,
                                mode=mode,
                                points=points,
                                iteration=iteration,
                                status=result["status"],
                                stages=stages,
                                paths=paths,
                                sources=dict(probe.sources),
                                solver_timings=result["timings"],
                                uninstrumented_ms=baseline_ms,
                                worker_ms=total,
                                prepare_ms=result["prepare_ms"],
                                guide_match=result.get("guide_match"),
                            )
                        )
                worker.entry.terrain.surface.close()
            print(f"Profiled {key}: {mode}, {repeats} repetitions, {points} points", flush=True)
    # cProfile runs separately. Its instrumentation overhead is not in the tables.
    trace = []
    control = read_rows(run / "mppi/control_latency.jsonl")
    cuts = [i for i in range(1, len(control)) if control[i]["cost_version"] < control[i - 1]["cost_version"]]
    start_stamp = control[cuts[-1] if cuts else 0]["scan_stamp"]
    for record in read_rows(run / "mppi/execution.jsonl"):
        if record.get("sim_time", 0) < start_stamp or not record.get("odom"):
            continue
        position = record["odom"]["position"]
        if not trace or np.linalg.norm(np.asarray(trace[-1]) - position) > 0.02:
            trace.append(position)
    (output / "publication_fixture.json").write_text(
        json.dumps(dict(row=cases[-1][1], result=initial, trace=trace))
    )
    key, row, path, reference = cases[-1]
    with native_log(output / "cprofile_native.log"):
        worker = PhysicalPlanner(output)
        worker.entry.terrain.access_state.completed = True
        request = dict(
            state=dict(row["odom"], acceleration=[0.0, 0.0]),
            goal=row["goal"],
            version=row["version"],
            time=row["sim_time"],
            cost_path=str(path),
            cost_version=1,
            reference_mode="global_path",
            reference_version=row["processed_reference_version"],
            reference=dict(path=str(reference), version=row["processed_reference_version"]),
            global_lookahead_m=3.0,
        )
        worker.step(request)
        request.update(cost_version=2, time=request["time"] + 0.1)
        worker.previous_motion = None
        worker.controller.reset(row["version"])
        profiler = cProfile.Profile()
        profiler.runcall(worker.step, request)
        profiler.dump_stats(str(output / "worker.prof"))
        worker.entry.terrain.surface.close()
    stream = io.StringIO()
    pstats.Stats(profiler, stream=stream).sort_stats("cumulative").print_stats(45)
    (output / "cprofile.txt").write_text(stream.getvalue())
    summary = dict(
        behavioral_checks=behavioral_checks,
        repeats_per_case=repeats,
        environment="offline, fixed recorded odom, one Torch CPU thread, frozen epoch_30",
        modes={},
    )
    for mode in ("fresh_map", "cached_map"):
        rows = [d for d in samples if d["mode"] == mode]
        names = sorted({name for d in rows for name in d["stages"]})
        denominator = sum(d["worker_ms"] for d in rows)
        stages = {}
        for name in names:
            inclusive = [d["stages"].get(name, {}).get("inclusive_ms", 0.0) for d in rows]
            exclusive = [d["stages"].get(name, {}).get("exclusive_ms", 0.0) for d in rows]
            stages[name] = dict(
                inclusive=stats(inclusive),
                exclusive=stats(exclusive),
                exclusive_share=sum(exclusive) / denominator,
                calls=sum(d["stages"].get(name, {}).get("calls", 0) for d in rows),
            )
        summary["modes"][mode] = dict(
            samples=len(rows),
            worker=stats([d["worker_ms"] for d in rows]),
            stages=stages,
            solver_timings=summarize(
                [d["solver_timings"] for d in rows], sorted({k for d in rows for k in d["solver_timings"]})
            ),
        )
    (output / "replay_samples.jsonl").write_text("\n".join(json.dumps(d) for d in samples) + "\n")
    return summary


def analyze_logs(run):
    """解析在线控制日志并汇总时延。"""
    control = read_rows(run / "mppi/control_latency.jsonl")
    # A frontend restart resets its cost-version counter. Keep the latest session.
    boundaries = [
        i for i in range(1, len(control)) if control[i]["cost_version"] < control[i - 1]["cost_version"]
    ]
    control = control[boundaries[-1] :] if boundaries else control
    cost = [
        d
        for d in read_rows(run / "cost/local/prediction_history.jsonl")
        if d.get("latency", {}).get("published")
    ]
    control_keys = sorted({k for d in control for k in d if k.endswith("_ms")})
    cost_keys = [
        "pipeline_s",
        "context_copy_s",
        "query_extract_s",
        "knn_filter.filter_s",
        "knn_filter.statistics_timing.index_s",
        "knn_filter.statistics_timing.knn_s",
        "knn_filter.statistics_timing.small_radius_s",
        "timing.voxel_s",
        "timing.correspondence_s",
        "timing.grouping_s",
        "timing.encoding_s",
        "timing.head_s",
        "timing.stitching_s",
        "timing.total_s",
        "latency.latest_scan_to_publish_s",
        "latency.latest_scan_wait_to_snapshot_s",
        "latency.result_to_publish_s",
        "transport_timing.worker_roundtrip_s",
    ]
    result = dict(
        control_samples=len(control),
        control_session_segments=len(boundaries) + 1,
        control_scope="latest frontend session, one accepted response per new cost version",
        cost_samples=len(cost),
        cost_scope="published Tiny predictions from the full recorded terrain-gentle run",
        control=summarize(control, control_keys),
        cost=summarize(cost, cost_keys, 1000.0),
    )
    if len(control) >= 4:
        quarter = len(control) // 4
        published = np.asarray([d["cmd_to_status_publish_ms"] for d in control])
        stamp = np.asarray([d["scan_stamp"] for d in control])
        result["publication_growth"] = dict(
            first_quarter=stats(published[:quarter]),
            last_quarter=stats(published[-quarter:]),
            correlation_with_sensor_time=float(np.corrcoef(stamp, published)[0, 1]),
            sensor_elapsed_s=(stamp - stamp[0]).tolist(),
            post_command_publish_ms=published.tolist(),
        )
    key_stages = ["knn_filter.filter_s", "timing.correspondence_s", "timing.encoding_s", "timing.head_s"]
    for key in key_stages:
        result["cost"][key]["mean_share_of_pipeline"] = sum(get(d, key) or 0.0 for d in cost) / sum(
            d["pipeline_s"] for d in cost
        )
    return result


def write_report(report, output, plots=True):
    # Raw timer fields remain available, but they are not presented as an
    # additive budget because several fields include one another.
    """写出性能报告并可选生成图表。"""
    (output / "report.json").write_text(json.dumps(report, indent=2))
    with (output / "online_timer_fields.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["group", "recorded_field", "samples", "mean_ms", "p50_ms", "p95_ms", "max_ms"])
        for name in ["control", "cost"]:
            for key, d in report["logs"][name].items():
                if d.get("samples"):
                    writer.writerow(
                        [name, key, *[d[k] for k in ["samples", "mean_ms", "p50_ms", "p95_ms", "max_ms"]]]
                    )
    from .profiling_detail import write_details

    write_details(run=Path(report["run"]), output=output, report=report, plots=plots)


def main():
    """命令行入口：运行运行时 profiling。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--logs-only", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    run = args.run or Path((ROOT / "outputs/entry_local/current_run.txt").read_text().strip())
    args.output.mkdir(parents=True, exist_ok=True)
    if (run / "mppi/command_history.jsonl").exists():
        # C++ records each actual command. The old Python tick/AST timing
        # boundaries are not applicable to the decoupled runtime.
        from .report_decoupled import report as report_cpp
        report_cpp(run / "mppi", args.output)
        return
    report = dict(
        run=str(run.resolve()),
        notes="No training, no ROS control, no planner parameter changes",
        logs=analyze_logs(run),
    )
    if not args.logs_only:
        report["replay"] = replay(run, args.output, args.repeats)
    write_report(report, args.output, not args.no_plots)
    print(
        json.dumps(
            dict(
                report=str(args.output / "report.md"),
                plot=None if args.no_plots else str(args.output / "detailed_breakdown.png"),
            )
        )
    )


if __name__ == "__main__":
    main()
