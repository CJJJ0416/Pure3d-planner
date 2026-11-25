# 动作条件未来 cost 监督预览

用途：在 terrain-gentle 的同一起点复制同一份历史观测，分出停车、前进、左移和右移。通过后续真实射线观测和冻结 PTv3 + cost head 生成未来监督。这里没有训练，也没有未来预测网络。

配置：[config.json](/home/cjh/Pure3D_ws/Simulator/scanning/future_cost/config.json)。在线 cost 配置只读，Tiny49 权重校验值固定。默认 4 个位置、16 条分支、52 份独立 cost 结果。四分支共享 t=0，因此对比图有 64 个面板。

```bash
cd /home/cjh/Pure3D_ws
/home/cjh/miniconda3/envs/pure3d-ptv3/bin/python -m unittest Simulator.scanning.future_cost.test_future_cost
/home/cjh/miniconda3/envs/pure3d-ptv3/bin/python -m Simulator.scanning.future_cost
```

先看第一组：

```bash
/home/cjh/miniconda3/envs/pure3d-ptv3/bin/python -m Simulator.scanning.future_cost --cases down_f1_to_f0
```

之后执行默认命令即可补齐。已完成的采集和分析会复用。更换配置、权重、场景或设备时必须通过 `--output` 指定新目录，避免混用标签。命令从工作区根目录运行。可用 `--stage scan|predict|render|verify` 单独执行阶段。射线支持 Warp CPU，PTv3 推理需要 CUDA。

默认结果目录：`/home/cjh/Pure3D_ws/datasets/simulation/terrain_gentle_future_cost_pilot_20261124/`。

- `config.resolved.json`、`model.json`：完整配置、安装外参和模型、场景、扫描模式指纹。
- `dataset_index.json`：16 个动作分支及公共输入、未来标签的相对路径。`same_history_group` 标记共享历史，后续划分数据集时同组不可拆分。
- `<case>/common/scans`：公共历史，仅保存一份。t=0 之前只有这些输入。
- `<case>/<action>/scans`：分支后各自 15 帧，包含每条射线的时间、位姿、原始返回和世界坐标。
- `common/h0000` 和 `<action>/h0500|h1000|h1500`：原始/过滤上下文、query 索引、原始 trav_cost、版本及阶段耗时。
- `comparison.npz`：世界 XYZ 整数体素、当前与未来代价、两份有效掩码及差值。缺失代价为 NaN，不能视为可通行零代价。
- 每组 `cost_grid.png`、`delta_grid.png`、`height_grid.png`、`future_3d.png`，以及总览 `pilot_summary.png`、`REPORT.md`、`summary.json`。

## 时间和坐标

公共历史 2 秒，10 Hz，每帧 10,000 射线。分支开始记为 t=0，未来监督取完整接收第 5、10、15 帧后的地图。停车继续扫描。运动从静止匀加速到前进 0.30 m/s 或横移 0.20 m/s，1.5 秒内分别位移 0.375 m 和 0.25 m。无 yaw/roll/pitch 变化。

地图在重力对齐的 world 中，模型输入只有截至标签时刻的观测。射线使用实际 A1 base→laser_livox 安装外参。场景网格只用于射线遮挡和预设平台轨迹检查，不直接输入 cost head，也不填补缺测。

沿用既有离线扫描配置的 20 m 量程和 [-7°, 52°] FOV，与 Gazebo 40 m 量程有区别。本批用于观察控制动作引起的未来输入和 cost 变化，不等同于 Faster-LIO 或 A1 物理闭环结果。

## 对比规则

保留原始逐点 cost，不人为置零或平滑。主图固定 [0,1] 色标，差值图固定 ±0.25，超出范围用端点颜色显示并在色条标注，统计仍使用完整数值。比较基于 0.05 m 世界三维体素，同 XY 不同高度保持独立。仅公共有效体素参与代价差值统计。新观测、进入 ROI、离开 ROI 和 ROI 内丢失分开计数。图中的降采样、地面高度带和侧视带只用于显示。

`verify` 检查共同历史、未来扫描时间、完整安装外参、点与 cost 对应、重编码一致性和缺失值。各组固定输入强制重编码一次，最大差异要求 ≤1e-3。停车也可能因新增扫描而改变 cost，不预设代价必须降低。

耗时包含离线快照、KNN 和冻结推理，包含第一轮冷启动。射线/存储另计。它不是在线 ROS、Faster-LIO 的端到端耗时。
