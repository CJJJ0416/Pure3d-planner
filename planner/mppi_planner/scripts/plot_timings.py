"""将已保存的耗时账本画图，不重新运行推理或仿真。

Usage: python3 -m planner.mppi_planner.scripts.plot_timings --input <profile directory>
输入 report.json、detailed_report.json 和 publication_report.json。
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
import numpy as np

WORKER_LABELS = {
    "edge_sample_kdtree": "连边采样 KD-tree 构造",
    "edge_deduplication": "连边去重",
    "risk_query": "风险网络查询",
    "risk_encode": "风险网络编码",
    "tomogram_projection": "Tomogram 投影",
    "native_graph_filter": "原生图连边筛选",
    "curved_seeds": "弯曲路线初值生成",
    "native_graph_export": "原生图导出",
    "raw_cost_lookup": "原始 cost 查表",
    "native_surface_build": "原生稀疏表面构建",
    "swept_cost": "沿途 cost 检查余项",
    "goal_field_lookup": "目标代价场插值",
    "control_projection": "控制与 jerk 约束投影",
    "reverse_geodesic_search": "反向测地搜索",
    "motion_cost_validity": "运动与 cost 约束余项",
    "motion_integration": "运动模型积分",
    "trajectory_score": "评分算术余项",
    "final_selection": "最终选轨余项",
    "edge_sample_arrays": "连边采样数组生成",
    "surface_map": "表面地图装配余项",
    "surface_graph": "稀疏图装配余项",
    "native_graph_sparse": "原生图稀疏矩阵装配",
    "noise_sample_project": "噪声与采样装配余项",
    "spatial_tree_search": "空间候选树搜索",
    "spatial_guides": "空间引导装配余项",
    "spatial_diversity": "路线差异筛选",
    "mppi_solve": "在线求解包装余项",
    "braking_qp": "制动 QP",
    "direction_seeds": "方向初值生成",
    "native_vst_initialize": "原生 VST 初始化",
}
PUBLICATION_LABELS = {
    "prediction": "预测轨迹",
    "execution": "短时执行段",
    "local_goal": "局部目标 Marker",
    "selected_path": "选中轨迹 Marker",
    "history_trace": "完整历史轨迹",
    "spatial_markers": "空间候选 Marker",
    "mppi_markers": "MPPI 候选 Marker",
    "start_exemption": "初始接入显示",
    "hud": "HUD 文字",
    "candidates_cdr": "候选消息首次序列化",
    "candidates_copy_cdr": "候选消息重复序列化",
    "status": "JSON 状态消息",
}


def configure():
    """配置 matplotlib 字体、尺寸和全局样式。"""
    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.exists():
        fontManager.addfont(str(font))
        plt.rcParams["font.family"] = FontProperties(fname=str(font)).get_name()
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "savefig.facecolor": "white",
            "svg.fonttype": "path",
        }
    )


def save(fig, output, name):
    """同时保存 PNG/SVG 图并关闭画布。"""
    for extension in ("png", "svg"):
        fig.savefig(output / f"{name}.{extension}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def online_plot(detail, output):
    """绘制在线控制链路的分阶段时延。"""
    fig, axes = plt.subplots(
        1, 2, figsize=(17, 12), layout="constrained", gridspec_kw={"width_ratios": [1, 1.15]}
    )
    for ax, key, title, color in zip(
        axes,
        ["control", "cost"],
        ["在线规划：cost 回调 → 速度发布", "在线感知：最新 cloud 回调 → cost 发布"],
        ["#277da8", "#278b7d"],
    ):
        group = detail[key]
        rows = sorted(group["leaves"], key=lambda r: -r["mean_ms"])
        assert abs(sum(r["mean_ms"] for r in rows) - group["total"]["mean_ms"]) < 1e-6
        labels = [r["label"].replace("：未细分余项", "：余项") for r in rows]
        y = np.arange(len(rows))
        mean = np.array([r["mean_ms"] for r in rows])
        ax.barh(y, mean, height=0.64, color=color, alpha=0.85, label="均值")
        ax.scatter([r["p50_ms"] for r in rows], y, s=23, color="#192f42", label="P50", zorder=3)
        ax.scatter(
            [r["p95_ms"] for r in rows],
            y,
            s=30,
            marker="D",
            facecolor="white",
            edgecolor="#d28b26",
            label="P95",
            zorder=3,
        )
        xmax = max(r["p95_ms"] for r in rows)
        for pos, value in zip(y, mean):
            ax.text(value + xmax * 0.018, pos - 0.24, f"{value:.2f}", va="bottom", fontsize=8)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_xlim(0, xmax * 1.2)
        total = group["total"]
        ax.set(
            title=f'{title}\n均值合计 {total["mean_ms"]:.2f} ms · 样本 {total["samples"]}',
            xlabel="独占墙钟耗时（ms）",
        )
        ax.grid(axis="x", alpha=0.18)
        ax.set_axisbelow(True)
        ax.legend(loc="lower right", frameon=False)
    fig.suptitle("在线耗时分解：仅绘制不重叠分项", fontsize=18)
    fig.supxlabel("数字标注为均值。各面板均值可相加，P50/P95 不相加。两条链路分别统计。", fontsize=10)
    save(fig, output, "01_online_exclusive")


def worker_plot(report, output):
    """绘制 worker 重放各模式的阶段耗时。"""
    groups = report["replay"]["modes"]
    fresh, cached = groups["fresh_map"], groups["cached_map"]
    names = sorted(fresh["stages"], key=lambda k: -fresh["stages"][k]["exclusive"]["mean_ms"])
    shown = names[:28]
    remaining = [k for k in set(fresh["stages"]) | set(cached["stages"]) if k not in shown]
    labels = [WORKER_LABELS.get(k, k) for k in shown] + [f"其余独占项合计（{len(remaining)} 项）"]
    values = []
    for group in (fresh, cached):

        def mean(name):
            """读取某分组某阶段的平均耗时。"""
            return group["stages"].get(name, {}).get("exclusive", {}).get("mean_ms", 0.0)

        row = [mean(k) for k in shown] + [sum(mean(k) for k in remaining)]
        assert abs(sum(row) - group["worker"]["mean_ms"]) < 1e-6
        values.append(row)
    fig, ax = plt.subplots(figsize=(13, 13), layout="constrained")
    y = np.arange(len(labels))
    for offset, series, group, color, label in zip(
        [-0.19, 0.19], values, [fresh, cached], ["#277da8", "#e49b48"], ["新 cost 地图", "相同地图缓存"]
    ):
        ax.barh(
            y + offset,
            series,
            height=0.35,
            color=color,
            label=f'{label} · worker 均值 {group["worker"]["mean_ms"]:.2f} ms',
        )
        for pos, value in zip(y + offset, series):
            if value >= 0.04:
                ax.text(value + 0.13, pos, f"{value:.2f}", va="center", fontsize=8)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set(xlabel="独占墙钟耗时均值（ms）", xlim=(0, max(map(max, values)) * 1.18))
    ax.grid(axis="x", alpha=0.18)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False)
    fig.suptitle("离线 worker：新地图与缓存地图逐项对照", fontsize=18)
    fig.supxlabel(
        "每组 48 次固定快照复算。函数内部子调用已扣除，同名独占时间合并。\n含细粒度探针开销，无 Gazebo/LIO/GPU 并发负载。",
        fontsize=10,
    )
    save(fig, output, "02_worker_exclusive")


def publication_plot(report, output):
    """绘制发布链路各阶段的耗时构成。"""
    rows = report["rows"]
    counts = sorted({r["trace_points"] for r in rows})
    full = [r for r in rows if r["trace_points"] == counts[-1]]
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), layout="constrained")
    y = np.arange(len(full))
    build = [r["construction"]["mean_ms"] for r in full]
    cdr = [r["cdr"]["mean_ms"] for r in full]
    ax = axes[0]
    ax.barh(y, build, color="#278b8f", label="构造及非 CDR 语句")
    ax.barh(y, cdr, left=build, color="#e49b48", label="CDR 序列化")
    for pos, a, b in zip(y, build, cdr):
        ax.text(a + b + 0.3, pos, f"{a+b:.2f}", va="center", fontsize=9)
    ax.set_yticks(y, [PUBLICATION_LABELS[r["stage"]] for r in full])
    ax.invert_yaxis()
    ax.set(
        title=f"发布相关语句 · 历史轨迹 {counts[-1]} 点",
        xlabel="独占耗时均值（ms）",
        xlim=(0, max(np.array(build) + cdr) * 1.18),
    )
    ax.legend(loc="lower right", frameon=False)
    traces = [
        next(r for r in rows if r["trace_points"] == n and r["stage"] == "history_trace") for n in counts
    ]
    ax = axes[1]
    for key, label, color in [
        ("construction", "历史轨迹构造", "#278b8f"),
        ("cdr", "历史轨迹 CDR", "#e49b48"),
    ]:
        values = [r[key]["mean_ms"] for r in traces]
        ax.plot(counts, values, "o-", color=color, label=label, linewidth=2)
        for n, value in zip(counts, values):
            offset = 7 if key == "construction" else -14
            ax.annotate(
                f"{value:.2f}",
                (n, value),
                xytext=(0, offset),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )
    ax.set(xlabel="重建历史轨迹点数", ylabel="耗时均值（ms）", title="其他输入固定，仅改变历史轨迹长度")
    ax.margins(x=0.1, y=0.15)
    ax.legend(frameon=False)
    for ax in axes:
        ax.grid(alpha=0.18)
        ax.set_axisbelow(True)
    fig.suptitle("离线消息发布开销分解", fontsize=18)
    fig.supxlabel(
        "每个长度测量 12 次。历史轨迹从日志重建，不含 DDS 传输、RViz 渲染和在线并发负载。", fontsize=10
    )
    save(fig, output, "03_publication")


def main():
    """命令行入口：读取性能报告并生成图表。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.input / "plots"
    output.mkdir(parents=True, exist_ok=True)
    configure()
    detail = json.loads((args.input / "detailed_report.json").read_text())
    report = json.loads((args.input / "report.json").read_text())
    online_plot(detail, output)
    if report.get("replay"):
        worker_plot(report, output)
    path = args.input / "publication_report.json"
    if path.exists():
        publication_plot(json.loads(path.read_text()), output)
    print(json.dumps(dict(output=str(output.resolve()), files=sorted(p.name for p in output.iterdir()))))


if __name__ == "__main__":
    main()
