# CostNav-MPC

**状态：已停用的实验组件。** 2026-11-25 按用户要求回到 [CostNav-MPPI](../mppi_planner/README.md)。本目录的分层价值与路线生成网络不作为当前方案，不继续训练或接入控制。保留源码、已有权重和报告供复查。以下描述均为历史实验记录。

独立组件位置：`/home/cjh/Pure3D_ws/planner/costnav_mpc`。原 `planner/learning_planner/costnav_mpc` 已迁出，不保留重复目录或软链接。

停用前的方案：**VST＋GPMP 长路径调度间隔至少 3 m 的 local goal，多段短 Dijkstra 提供多路线教师，网络学习路线生成与整段排序，现有 MPC 继续跟踪。**

独立实现见 [Light 路线蒸馏组件](learning/light_route_distill/README.md)。当前学生只读取局部图、当前机身 XYZ/yaw 和当前 local goal。最新运行使用清洗后的 600 条数据，已按用户要求停止，最近完整保存第 14 轮。[训练状态](../../runs/planner/light_route_clean600_20261125/train_30epochs/training.json)、[MAE/RMSE/loss](../../runs/planner/light_route_clean600_20261125/metrics/history.csv)和[进度](../../runs/planner/light_route_clean600_20261125/progress.json)位于唯一保留的学习规划结果目录。现有在线 MPPI 和 MPC 控制接口保持原实现。

以下为历史分层价值模型的失败结论。其旧运行目录和废弃权重已清理，摘要见[清理记录](../../runs/planner/cleanup_20261125/discarded_run_summaries.json)。

该历史实验曾使用 6000 个 GT 窗口完成 30 轮训练，选用第 27 轮的 3 m 候选。测试排序正确率 96.19%，高度目标组成组选对率 54.81%（74/135），未通过模型验收，未切换在线入口。

[二维路径／cost 预览](../../outputs/planner/costnav_mpc_branch_v2_20261125/final_report/test_preview/paths_cost_2d.png)与[完整报告](../../outputs/planner/costnav_mpc_branch_v2_20261125/final_report/REPORT.md)保留基线、失败组、数据和模型校验值。独立查询批次 P95 为 2.12 ms，新地图到首次查询 P95 为 30.13 ms，后者含文件加载、FPS、传输与编码，不含建图、搜索、QP 或 ROS。

[高度组离线诊断](../../outputs/planner/costnav_mpc_height_diagnosis_20261125/REPORT.md)进一步核对了该指标的含义。54.81% 实际是成对 local goal 的首分支联合正确率。原始最终 goal 同 XY，但经各自 GPMP 取 3 m 后，训练、验证和测试均没有同 XY 的 local goal 对。原指标与报告保留，纯 Z 选层能力需另设受控评估。本次诊断未继续训练，提供四组 GT／网络价值和路线对照，以及搜索重复扩展审计。

[借鉴旧 8 组 MPPI 的前端修订建议](docs/GROUPED_ROUTE_FRONTEND.md)与[冻结前缀对照](../../outputs/planner/costnav_mpc_grouped_prefix_probe_20261125/REPORT.md)保留候选覆盖和路线级评价的分析。当前采用多路线思想训练前端，跟踪端沿用现有 MPC。原模型验收状态不因该对照改变。

[旧 QP 方案记录](docs/LAYERED_GRAPH_QP_MPC.md)保留当时的设计，不是当前实施入口。

[训练方案重审与标签审计](docs/TRAINING_REVISION.md)保留面向图搜索的查询分工、困难分支排序和价值等分分析。运行结果按最终版本保留规则清理。

## Usage

在工作区根目录使用：

```bash
cd /home/cjh/Pure3D_ws
python3 -m planner.costnav_mpc --help
python3 -m planner.costnav_mpc plan --full
```

当前数据清洗与训练命令见[路线蒸馏组件](learning/light_route_distill/README.md)。[分层分支价值训练 v2](learning/layered_risk_value/README.md)及[本组件物理图工具](learning/physical_field/README.md)保留源码供查阅，废弃运行结果已删除。

```bash
LRV_PY=/home/cjh/miniconda3/envs/pure3d-ptv3/bin/python
"$LRV_PY" -m planner.costnav_mpc prepare --help
"$LRV_PY" -m planner.costnav_mpc validate --help
"$LRV_PY" -m planner.costnav_mpc review --help
"$LRV_PY" -m planner.costnav_mpc train --help
```

基础地图与编码配置位于本目录 `learning/physical_field/config.py`，新标签、损失与课程实现位于 `planner/costnav_mpc/learning/layered_risk_value`。正式训练要求 6000 个已校验的 v2 窗口和一致的 manifest 校验值。这里的 `train` 是新分层模型训练入口。

## 二维预览与训练报告

每 3 轮输出 `review_epoch_NN/paths_cost_2d.png`，叠加 GT cost、网络引导选路、精确图搜索参考及起终点 Z。`height_profiles.png` 单独展示路线高度。二维投影只用于显示，模型与图搜索继续保留物理层。

`visualization/layered_field_preview.py` 提供 GT／网络 cost 和 GT／网络剩余价值的同位置二维对照。它检查数据指纹并加载指定权重，路径来源由 `--examples` 指定。绘图输出不发布控制。

```bash
"$LRV_PY" -m planner.costnav_mpc.visualization.layered_field_preview \
  --dataset <v2数据目录> --checkpoint <模型checkpoint> \
  --examples <对应review目录/examples.json> --output <图像目录>

# 训练与一次留出测试均完成后生成报告
"$LRV_PY" -m planner.costnav_mpc.evaluation.layered_training_report \
  --run <训练目录> --dataset <v2数据目录> --output <报告目录>

# 训练结束后独立测量，避免与训练争用 GPU
"$LRV_PY" -m planner.costnav_mpc.evaluation.layered_inference_benchmark \
  --run <训练目录> --dataset <v2数据目录> --output <benchmark.json>
```

推理计时分别记录文件加载、CPU FPS、传输、地图编码、首次查询与缓存查询。查询批次为 128 个风险点、128 个分支末端及可见目标的边界查询，不含 Tomogram 转换、建图、搜索、QP 或 ROS 通信。

固定 Z 基线通过显式命名空间运行：

```bash
python3 -m planner.costnav_mpc baseline --help
"$LRV_PY" -m planner.costnav_mpc baseline interactive --help
# 历史虚拟 odom 启动源码见 runs/entrance_archive_20261124/manifest.json
```

`configs/`、`control/`、`geometry/`、`models/`、`inference/`、`training/`、`evaluation/`、`visualization/` 和 `verification/` 现在包含本 planner 的实际实现，已移除历史兼容转发。固定 Z 数值基线由本目录 `control/mpc.py` 提供，详见[基线说明](docs/LEGACY_BASELINE.md)。旧在线底盘实验入口仍停用。

## 当前路线组件与跟踪器边界

| 位置 | 后续职责 |
|---|---|
| `learning/light_route_distill/waypoints.py` | VST 长路线调度，三维弧长和直线距离均至少 3 m，按实际位置推进 |
| `learning/light_route_distill/graph.py` | 仅离线教师使用短 Dijkstra，GT 价值在每段展开后评分并保留多方向分支 |
| `learning/light_route_distill/model.py` | 学生生成最多八条合法支撑链并评价整段代价 |
| `learning/light_route_distill/episodes.py` | local goal 之间递归前进、重新观察窗口和标注，不拉回 GPMP 曲线 |
| `learning/light_route_distill/runtime.py` | 返回 XYZ 路线、物理节点引用、版本与状态，不发布速度 |
| 现有 MPC | 保留轨迹跟踪、限速、速度连续性与控制发布 |

路线组件通过离线训练和验证后再接入。当前没有修改在线控制入口。

## 独立实现边界

路线学习、物理图编码、候选生成、路线差异筛选与连续控制均由本目录维护。`learning/physical_field/` 提供本 planner 的基础模型与物理图工具，`geometry/{candidates,spatial_candidates,route_diversity}.py` 提供本 planner 的候选实现，`control/` 提供自身的 MPC 与制动求解。运行和学习代码不导入、继承或启动 MPPI、Light Planner，也不依赖已移除的历史学习目录。

`common/` 仅提供地图容器、外部 VST 原生接口、消息转换和编译等基础设施。现有数据、训练状态和权重保持原样，本轮未启动训练。独立性检查见 `python3 -m unittest planner.verification.independence`。
