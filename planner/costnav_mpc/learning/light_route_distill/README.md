# Local-goal-only 分层路线组件

**已停用。** 当前使用 [CostNav-MPPI](../../../mppi_planner/README.md)，不继续本组件的训练或在线接入。以下为保留的实验设计和命令记录。

此组件学习路线生成和排序，现有 MPC 负责连续跟踪。当前先交付修订后的 300 状态数据预览，数据检查通过后再扩充和训练。

## 输入、教师与学生

```text
terrain-gentle GT Tomogram
    → 原生 VST A*＋GPMP 长路线，机身高度 +0.32m 一次
    → 按三维弧长和直线距离均 ≥3m 调度 local goal
    → 多段 ≤1m 短 Dijkstra，逐段按前缀＋GT剩余代价保留多方向
    → 八条 ≤3m 合法教师路线，实际前进约 0.4m 后重新裁剪与标注

学生：局部分层图＋当前机身 XYZ/yaw＋当前 local goal
    → MLP＋两层 GNN＋128 个地图 token＋两层四头注意力
    → 八个 GRU64 合法邻居解码器，生成 ≤64 节点、≤3m 前缀
    → 各末端查询剩余价值，Q = 前缀实际代价＋预测剩余价值
    → 选中的 XYZ 路线 → 现有 MPC
```

输入不包含最终 goal、速度和 GT 标签。没有 GPMP 路径贴合、速度匹配或轨迹模仿损失。地图编码按版本与固定地图锚点缓存，当前 pose 或 goal 更新不重新编码地图。

节点保留真实物理层和高度，不压成 XY 单图。GT 通行条件为原生 `cost≤15`，归一化 `cost/50≤0.3`。边权为 `三维边长×(1+4×平均 cost)`。推理使用现有物理图及连通掩码，不调用教师搜索，不新增边。

解码没有可任意提前触发的 END/STOP 头。结束条件是到达 local goal、3m/64节点预算或没有合法未访问邻居。普通前缀结束不表示人工 goal 到达。调度仅在实际位置满足 XY≤0.5m、Z误差≤0.15m 后切换 local goal。最终 goal 保存在调度元数据中，不送入网络。

## 监督范围与损失

主样本的 local goal 必须在当前窗口可见且连通。窗口尺寸为 6.4×6.4×5m，剩余价值由当前窗口内反向 Dijkstra 得到。价值头只读取末端位置、地图和 local goal，不重复读取已走前缀或当前 odom。

八条教师路线与自由学生模式用全链 XYZ/边重合度做 Hungarian 集合匹配，再用带合法邻居掩码的交叉熵训练生成。66 个价值查询含起点、目标以及普通/边界节点。目标节点价值为零，无穷值不参与回归。

```text
L = L生成 + 0.5 L教师偏好 + 0.5 L剩余价值 + 0.5 L路线排序
```

盒外或当前图断连目标单独保存为辅助数据，只训练 `0.25 L生成`。其偏好、价值和排序标签全部掩码。GT 全局值仅帮助辅助教师生成合法前缀，不作为学生能从当前窗口得知的精确值。

数据类型为 `light_route_distill_local_gt_v2`，模型类型为 `light_route_distill_local_v2`。旧数据与 checkpoint 保留。

## 当前数据与检查

修订预览位于 `/home/cjh/Pure3D_ws/datasets/planner/light_route_local_v2_20261125/pilot`。
可视化与报告位于 `/home/cjh/Pure3D_ws/outputs/planner/light_route_local_v2_20261125`。

- 主样本 300，辅助样本 85。主样本划分 210/45/45。
- 各集合困难绕行比例至少 20%，真实 goal 高差 >0.15m 至少 30%。通过真实 GT 查询补样，不修改 cost 或 Z 凑数。
- 21 条教师长路线图上递归完成，800 个教师状态，95 个 local-goal 间隔。
- `validation.json` 检查标签、图边、预算、辅助掩码、间隔、调度和集合隔离。
- `preflight.json` 检查前后向、缓存、输入契约与辅助损失。没有 optimizer step。

正式主样本目标 6000，按 4200/900/900 划分。场景构成为平地/绕障/上楼/下楼/高度目标组 20/30/20/20/10。旋梯排除，独立验证地图 seed=821112。最终目标组只是调度数据，不能用其前缀排名冒充纯 Z 选层准确率。

## 独立命令

在 `/home/cjh/Pure3D_ws` 执行。原生 VST worker 用 `/usr/bin/python3`，Torch 接口使用下列环境。

```bash
ROUTE_PY=/home/cjh/miniconda3/envs/pure3d-ptv3/bin/python
DATA=/home/cjh/Pure3D_ws/datasets/planner/light_route_local_v2_20261125/pilot
OUT=/home/cjh/Pure3D_ws/outputs/planner/light_route_local_v2_20261125

"$ROUTE_PY" -m planner.costnav_mpc.learning.light_route_distill validate --dataset "$DATA"
"$ROUTE_PY" -m planner.costnav_mpc.learning.light_route_distill review --dataset "$DATA" --output "$OUT"
"$ROUTE_PY" -m planner.costnav_mpc.learning.light_route_distill preflight --dataset "$DATA" --output "$OUT/preflight.json"
"$ROUTE_PY" -m planner.costnav_mpc.learning.light_route_distill report --dataset "$DATA" --output "$OUT"

# 只读文本进度，添加 --watch 每秒刷新
"$ROUTE_PY" -m planner.costnav_mpc.learning.light_route_distill status --progress "$DATA/progress.json" --watch
```

`progress.json` 顶部提供 `progress_bar` 和 `progress_bars`，分开显示教师、数据、接口检查和训练。后续训练目录同样自动写入轮次、轮内样本和验证/测试进度。训练 0/30 表示尚未启动。

```bash
# 新预览，不覆盖当前目录。默认复用已核验的原生 VST 长路线调度库。
"$ROUTE_PY" -m planner.costnav_mpc.learning.light_route_distill prepare \
  --seed-dataset /home/cjh/Pure3D_ws/datasets/planner/light_route_long_20261125/pilot_v2 \
  --output <新预览目录> --windows 300

# 数据预览检查后再执行。sha 为 reviewed-pilot 指向的 manifest 文件校验值。
"$ROUTE_PY" -m planner.costnav_mpc.learning.light_route_distill prepare \
  --output <全量新目录> --windows 6000 \
  --reviewed-pilot "$DATA/manifest.json" --reviewed-pilot-sha <已检查的manifest SHA256>

# 全量数据校验与检查后才显式训练
"$ROUTE_PY" -m planner.costnav_mpc.learning.light_route_distill train \
  --dataset <全量目录> --output <新训练目录> \
  --reviewed-manifest-sha256 <全量manifest SHA256> --epochs 30 --device cuda
```

`prepare` 不训练。300 状态预览被训练入口拒绝，正式训练要求 6000 个校验一致、明确检查过的主样本。

## 课程与验收

AdamW，学习率 1e-3、权重衰减 1e-4、梯度裁剪 5、有效 batch 8。课程从平地绕障，到直梯和普通坡道，再到折返及高度目标组，local goal 间隔始终 ≥3m。每阶段至少 6 轮，总上限 30 轮。

每 3 轮绘制固定验证窗口与完整学生递归轨迹。第 6 轮起每次检查后从学生实际访问的训练状态重标注最多 512 个样本，重放池最多 4200，初始/重放采样约 70/30。验证和测试不进入训练池。

进阶条件为教师池排序≥85%、学生候选覆盖≥75%、可见 local goal 图上到达≥85%、非法边为零。最终测试要求可见 local goal 到达≥90%、困难绕行到达≥85%、非法边为零。完整长路线包括盒外目标，另行报告。固定图上的 goal-Z/map-Z 特征消融用于检查高度使用情况，不更改物理图。

本组件不生成速度标签。后续由原 MPC 进行速度连续性和闭环集成验证。

## 对外接口

```python
planner = RoutePlanner(model)
planner.encode_map(raw_graph, map_version)
plan = planner.plan(raw_graph, local_goal_xyz, map_version,
                    start_node=physical_node, body_xyz=odom_xyz, body_yaw=odom_yaw)
```

返回 `RoutePlan`：地图版本、目标、候选节点引用与 XYZ、预测 Q、选择编号、选中路径、候选结束原因、状态和编码/解码/评分耗时。调用方维护实际 odom、VST 调度及原 MPC，不在该模块发布 `/cmd_vel`。

## 600 条清洗数据与 30 轮训练

2026-11-25 按用户要求将原 6000 目标改为清洗后的 600 条，保留原数据用于追溯。数据位于 `/home/cjh/Pure3D_ws/datasets/planner/light_route_local_v2_20261125/clean600`，划分 420/90/90。各集合困难绕行占 20%，按“相同三维 goal、起点距离≤0.2m、物理地图 Jaccard≥0.9”检查，近重复任务对为零。上楼、下楼类别另按真实目标高度差检查。

清洗入口为 `curate --source <失败的full目录> --pilot <已检查的pilot目录> --output <新目录>`。600 条训练必须显式使用 `--expected-windows 600`，校验要求为 `curated_600`、实际数据量与 SHA 一致、独立清洗检查通过。默认 6000 的旧门禁仍保留。

本轮固定 600 条监督，训练使用 `--epochs 30 --dagger-per-round 0 --device cuda`。网络、损失、课程门限和原 MPC 不变。运行与指标位于 `/home/cjh/Pure3D_ws/runs/planner/light_route_clean600_20261125`。

`metrics` 独立 CPU 监控从 checkpoint 计算固定全部 90 个验证窗口的 V/Q MAE、RMSE、总 loss 与分项 loss。详见运行目录下 `metrics/README.md`。该评估不改变参数或选定课程门限。训练完成后才计算最终选定模型的测试集误差。
