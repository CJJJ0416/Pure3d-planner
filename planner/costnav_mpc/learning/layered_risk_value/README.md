# 分层分支价值训练 v2

目的：为 CostNav-MPC 的物理图搜索训练三维剩余价值与分支排序，风险头提供辅助环境评价。QP 控制在训练验收通过后另行实施。

模型参数结构继续使用 `layered_risk_value_v1`。本目录的数据与损失类型为 `layered_branch_value_gt_v2`，旧版代码、数据和 checkpoint 均保留。几何、原生 VST 导出和基础配置由本 planner 的 `learning/physical_field/` 提供。运行时不导入其它 planner。

## 数据与标签

- 仅使用 terrain-gentle GT。门限 cost≤15，归一化 cost/50，机身参考高度 0.32 m，地图盒 6.4×6.4×5 m。
- 原生 VST A*＋GPMP 仅提供三维状态和 local goal，排除旋梯。物理图边和缺测约束沿用已核对的生成器。
- 每窗口 128 个风险查询与最多 128 个合法分支查询。风险查询含真实非零高度差、边界和高 cost。
- 分支从同一决策节点展开，保存从当前状态出发的真实节点链、末端、实际前缀代价、组内配对与等价最优组。排除重复访问前缀节点和零长度前缀。
- 每档 goal 的价值仍由窗口内反向 Dijkstra 计算。断连保留 inf，回归屏蔽，可达标签为零。
- 同组分支比较实际前缀代价＋预测剩余价值。GT 差小于等于 0.05 的分支不强行排序，显式保存欧氏距离与 GT 排序冲突的困难配对。
- 保存真实三维 FPS token ID，避免每轮重复 FPS。每张地图独立消息传递、独立注意力，不跨 batch 交换环境信息。
- `goal_ref` 校验目标物理层。地图风险头不读取 goal，目标变化不改变地图编码语义。

原生 GPMP 查询以独立进程补齐时，每次设 8 s 超时，失败留原因，不用其他优化器替代，也不放宽门限。GT 裁剪可由 `source_prepare` 的 4 个 CPU worker 并行完成，逐任务固定种子并按顺序接收结果。

## 数据目录

`source_gt/` 保存原生路线、原始局部地图和精确图标签。主目录 `labels/` 保存 v2 分支、配对、风险采样和 token。`manifest.json` 绑定源数据 manifest、地图和生成器校验值，`validation.json` 独立检查物理链和排序语义。

本次预览：`datasets/planner/costnav_mpc_branch_v2_preview_20261125`。
本次正式数据：`datasets/planner/costnav_mpc_branch_v2_20261125`。
历史训练输出目录 `runs/planner/costnav_mpc_branch_v2_20261125` 已按用户要求清理。当前最终学习规划结果位于 `runs/planner/light_route_clean600_20261125`，历史摘要见 `runs/planner/cleanup_20261125/discarded_run_summaries.json`。

## Usage

```bash
cd /home/cjh/Pure3D_ws
export PYTHONPATH=/home/cjh/Pure3D_ws
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/costnav_v2_mpl
LRV_PY=/home/cjh/miniconda3/envs/pure3d-ptv3/bin/python

# 已完成且通过校验的源 GT → v2 标签
"$LRV_PY" -m planner.costnav_mpc prepare --source <source_gt目录> --output <新v2目录>
"$LRV_PY" -m planner.costnav_mpc validate --dataset <v2目录>
"$LRV_PY" -m planner.costnav_mpc review --dataset <v2目录> --output <预览输出目录>

# 保持正式数据 manifest 的校验值一致
"$LRV_PY" -m planner.costnav_mpc train --dataset <6000窗口v2目录> \
  --output <新训练目录> --reviewed-manifest-sha256 <manifest校验值> \
  --epochs 30 --device cuda --microbatch 4 --workers 2
```

二维预览输出为 `paths_cost_2d.png`。这是与所选路线关联的物理层显示，每个 XY 像素只显示一个真实节点，不改模型输入或图的多层结构。灰色表示没有匹配的已观测高度层，起终点保留 Z 标注。

`review --two-d-only` 可根据已有 `examples.json` 单独重绘二维图。训练每 3 轮自动保存该图，以及 `height_profiles.png`、`routes_risk_and_scores.png` 和逐例分支评分。

## 损失与课程

`L_value + L_branch + 0.2 L_reach + 0.1 L_goal + 0.2 (L_cost + L_distance + 0.2 L_direction)`。

价值回归使用 log1p，分支损失使用显式组内 GT 差异的 softplus 排序，方向使用有效掩码余弦，目标点监督零剩余价值。无专家位置、轨迹、速度匹配损失。

AdamW 1e-3，权衰减 1e-4，梯度裁剪 5，有效 batch 16。默认 GPU microbatch 4，梯度累积 4 次。共享编码器使用同参数结构的批量实现，保存静态 FPS 以减少重复处理。

课程为 0.75 → 1.5 → 3 m，每阶段至少 6 轮，总计最多 30 轮。每 3 轮在完整验证集测量并绘图，排序≥85%、有有效高度目标组且成组正确率≥90%、非法边和错层到达均为零后才进阶。

## 验证与 checkpoint

- 分别报告全部／困难分支排序、初始分支 GT regret、可达性、风险误差。
- 高度目标组只计入局部目标高度确有差异且 GT 最优首分支不重合的组，报告实际分母。
- 有回溯的有限搜索与精确回退分别统计。精确回退的成功不计入网络引导搜索成功。
- 地图规则保证的合法性与网络选路质量分别报告。
- `stage_N/best.pt` 按该阶段验证损失选取，`best_qualified.pt` 只保存满足该阶段指标的模型。
- 最终测试仅执行一次。记录所选 checkpoint 的实际 epoch、课程、数据与文件校验值。
- `complete` 表示训练流程结束，`curriculum_complete` 表示课程通过，`heldout_test_passed` 表示测试指标通过，`integration_ready` 要求三者及实际 3 m checkpoint 一致。

本轮只训练和离线验证，不切换在线规划器，也不把图路径或合成速度当作 Gazebo 控制结果。
