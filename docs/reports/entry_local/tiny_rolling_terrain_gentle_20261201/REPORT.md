# 2026-12-01 terrain-gentle 三条件 Tiny 在线仿真实录

Entry 使用第 27 轮 Utonia Tiny 权重。在 1,676 次有效发布中，每次快照均只调用一次编码器。新版从最新点云进入 Entry 回调到代价发布的 P50 为 **89.5 ms**，P95 为 **178.5 ms**。

## 运行配置

| 项目 | 实录设置 |
| --- | --- |
| 仿真 | Gazebo `terrain-gentle`，`flight-type=1`，人工目标后端 `gvf_mppi`，ROS 域 197 |
| 权重 | `runs/best.pt`，第 27 轮，`full3d_tiny_rolling_3cond_v1` |
| 滚动窗口 | `[8, 8, 7] m` 输入，`[6, 6, 5] m` 中央区发布代价，每侧 1 m 上下文 |
| FiLM 条件 | `clearance_min=0.5 m`、`slope_max=0.4 rad`、`step_max=0.2 m` |
| 输入与调度 | `/livox/lidar` 原始扫描，按扫描时刻的 Gazebo TF 注册到 `world`，CUDA KNN，按地图 revision 触发，`period_s=0` |
| 输出 | `/entry/local/cost_cloud`，点字段为 `x`、`y`、`z`、`trav_cost` |

权重 SHA256 为 `a1a5ae18e5e01053d32f1553361756a44cfee12a6af7c50b953c6958f3649a3d`。下方是本次实录的启动命令和配置。[Cost YAML](../../../../Entrance/config/local_cost_tiny_rolling.yaml)

```bash
./Entrance/shell/total_terminal.sh \
  --scene terrain-gentle --flight-type 1 --manual-goal-backend gvf_mppi \
  --cost-config Entrance/config/local_cost_tiny_rolling.yaml
```

实录使用基于 `1745513` 的本机工作区，其中有原始雷达配准、revision 调度和 GVF-MPPI 仿真启动接线的本地改动。复跑这份 YAML 需要这三项运行能力，以及单独部署上述 Tiny 权重和 GVF 风险权重。基础提交的启动器需要补齐这些运行改动才能执行同一命令。

## 在线耗时

对照为当日同场景的第 49 轮 Tiny 实录，使用 `[4, 4, 3] m` 固定核心分块。两组均取已发布、非空的推理结果，并各排除起始 10 次。延迟用主机单调时钟测量，单位为毫秒。

| 指标 | 新版整窗 P50 / P95 | 旧版分块 P50 / P95 |
| --- | ---: | ---: |
| Utonia 编码 | 31.4 / 44.7 | 146.2 / 238.3 |
| FiLM 和 CostHead | 3.5 / 6.0 | 13.0 / 25.2 |
| CUDA KNN | 8.3 / 12.6 | 10.0 / 16.9 |
| 入图后等待取快照 | 0.9 / 85.1 | 59.8 / 131.6 |
| 提交到 worker 返回 | 54.7 / 75.1 | 186.7 / 296.1 |
| 最新扫描回调到代价发布 | **89.5 / 178.5** | 288.3 / 413.2 |

新版与旧版分别保留 1,666 和 1,448 次计时样本。新版上下文点数中位数为 40,302，旧版为约 62,573。两条实录的快照、模型权重和上下文范围均有差异，因此这里衡量的是两套在线配置的运行差异。各阶段的分位数单独计算。

## GVF-MPPI 观测

在已有人工目标的仿真中被动观测 22 s，收到 184 条有效代价点云和 132 次非空 MPPI 轨迹更新，里程计记录的 XY 累计路程为 8.55 m。观测期间收到一次人工目标更新，最终状态为 `mppi_tracking`，到达尚未确认。

完整的分位数、各快照编码调用次数分布和闭环观测见[结构化结果](results.json)。本机实录位于 `outputs/entry_local/terminal_20261201_220148_770508/`，历史对照位于 `outputs/entry_local/terminal_20261201_141025_969299/`。
