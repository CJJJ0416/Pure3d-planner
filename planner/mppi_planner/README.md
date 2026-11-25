# CostNav-MPPI

本组件作为当前局部规划主方案。输入在线 LIO 的 `trav_cost`、机器人 odom 和 VST＋GPMP 全局路径，输出 MPPI 预测轨迹及 yaw-only `vx、vy、ωz`。使用第 30 轮 cost / 风险距离网络，网络权重固定。保留固定 Z、虚拟 odom 的离线对照入口。

2026-11-25 回到本实现。新分层价值和路线生成组件停用，不参与本组件的搜索、评分或速度发布。原始第 30 轮权重及离线回归资源固定保存在 `weights/planner/costnav_mppi/`，来源和 SHA256 见该目录的 `metadata.json`。在线场景仍为 `terrain-gentle`，资源包中的旧地图仅用于历史数值回归。

## 按 SCAN 职责分类

对照 `/home/cjh/glocal-nav2/src/SCAN-Planner/src/planner` 的功能模块组织 Python 包。MPPI 采样优化对应 SCAN 的 `bspline_opt` 职责，由 `mppi_opt` 实现。

```text
mppi_planner/
├── plan_manage/                 # 对应 SCAN plan_manage：运行、ROS 接口与进程调度
│   ├── gazebo.py                # 在线目标、P 启停、速度发布、状态与 RViz
│   ├── physical_worker.py       # 常驻数值 worker，衔接地图、候选和 MPPI
│   ├── interactive.py           # 隔离域 RViz 虚拟 odom 前端
│   ├── virtual_worker.py        # 虚拟 odom 常驻 worker
│   └── resources.py             # 模型、优化器源码等统一资源路径
├── plan_env/                    # 对应 SCAN plan_env：分层地图与代价查询
│   ├── live_scene.py            # 在线 cost → Tomogram、可达场与局部目标
│   ├── observed_terrain.py      # 稀疏观测图与公共起点接入的适配
│   ├── trajectory_field.py      # 支撑连边上的连续 XYZ 查询
│   ├── start_access.py          # 公共接入策略的 MPPI 适配与两种图匹配
│   └── SOURCE.json              # 复用代码的原始来源与校验值
├── path_searching/              # 对应 SCAN path_searching：参考路径与空间候选
│   ├── global_reference.py      # 全局路径三维投影、弧长前视、TF 和时序检查
│   ├── guides.py                # 本组件空间路线 → MPPI 多组初值
│   └── spatial_candidates.py    # 一次树搜索、分方向候选与端点评分
├── mppi_opt/                    # 采样、动力学约束、风险评分与选轨
│   ├── controller.py            # 分组 MPPI 数值优化器
│   └── online_controller.py     # 人工终点与滚动前缀的制动语义
├── traj_utils/                  # 对应 SCAN traj_utils：状态与显示工具
│   ├── coordinates.py          # 坐标旋转、odom → 规划状态
│   ├── motion_state.py         # 实测状态与上一轮执行状态衔接
│   └── planning_visualization.py # 离线轨迹、风险与速度绘图
├── scripts/                     # 离线评估、报告与 worker 接口检查
├── test/                        # 行为、全局参考与接口回归
├── __init__.py                  # 延迟加载的 CostMPPI / Options 公共接口
└── __main__.py                  # gazebo / interactive / evaluate / report 命令分发
```

公开 launch、运行 YAML、RViz 与 shell 统一位于 `Entrance/`。在线 worker 从 `plan_manage/resources.py` 获取资源，不依赖离线评估脚本。配置、固定风险网络和制动求解位于本组件 `mppi_opt/`，字段查询位于 `plan_env/`，稀疏支撑图与候选评分位于 `plan_env/support_graph/`。状态类型和执行生命周期也由本组件维护。运行代码不导入或启动 CostNav-MPC、Light Planner。

## 阅读顺序与依赖边界

在线数值链路从 [PhysicalPlanner.step](plan_manage/physical_worker.py) 开始，依次执行状态反馈、地图刷新、全局参考目标、空间引导/起点接入、局部目标选择、MPPI 或制动，最后组装 JSON。地图只在 cost 版本变化时刷新，目标版本变化才重置 MPPI。

| 需要理解的部分 | 入口 |
|---|---|
| 运动状态、限幅、实测反馈 | `traj_utils/motion_state.py` |
| 已观测地图与局部出口 | `plan_env/live_scene.py` |
| 空间候选与弯曲初值 | `path_searching/guides.py` |
| 分组采样、评分、选轨 | `mppi_opt/controller.py` |
| 人工终点与前缀制动 | `mppi_opt/online_controller.py` |
| 固定 Z 虚拟状态机 | `plan_manage/virtual_worker.py` |

`traj_utils` 不导入搜索器、优化器或运行入口。空间引导与优化器从这里共享运动辅助函数，空间引导不反向导入优化器。地图中的重力投影函数保留原数值规则，不再导入整个离线飞行原型。

数值 worker 使用本目录内的配置、网络、字段和制动实现。虚拟状态机在本组件内实现。离线评估仅运行单分布和分组 MPPI，历史 SLSQP 结果可由报告工具读取，评估程序不调用其它 planner。

计时汇总与 JSONL 读取统一放在 `scripts/profile_stats.py`，驱动和细分报告单向引用它，避免互相导入。源码分段探针仅存在于离线 profiling 工具，发布重放所需的消息类型也在调用处显式列出。

| 配置或入口 | 位置 |
|---|---|
| 完整仿真启动 | `Entrance/shell/total_terminal.sh` |
| A1 与 MPPI 组合 | `Entrance/launch/sim/_internal/a1.launch.py` |
| 全局 VST＋GPMP | `Entrance/launch/sim/global_path.launch.py` |
| 全局参考模式、话题与前视距离 | `Entrance/config/local_planners.yaml` |
| 在线 Tiny cost 与稳定上下文 | `Entrance/config/local_cost.yaml` |
| 起点接入、机身高度和状态衔接 | `Entrance/config/real/costnav.yaml` |
| 在线 RViz | `Entrance/config/local_cost.rviz` |

## 原仿真入口切换 planner

```bash
./Entrance/shell/total_terminal.sh --planner costnav-mppi --flight-type 4
```

当前场景为 `terrain-gentle`。总入口依次启动 Gazebo、键盘、Faster-LIO、Tiny cost 和原生 VST 五个独立终端。2→2→7 后先 P 缓停，拖动 GOAL 预览全局路径，再按 P 执行。速度只由 MPPI 发布，键盘保留模式键，SCAN 运行感知。

运行输入是 `/Odometry_gazebo` 和 `/entry/local/cost_cloud`，目标沿用 `/basic_controls/end_pos` 与 `/scan/goal`。`/pure_path` 显示 MPPI 预测，`/entry/mppi/status` 记录在线 cost 版本、处理版本和停止原因。原始 trav_cost 保持 0..1，未知单元为 1。在线预测沿用原 Light 的 **0.8** 通行门限，可用 `--cost-limit` 覆盖。离线 GT VST 数值实验仍使用独立的 **0.3** 门限，两者不混用。

在线适配复用现有 `Tomogram.observed` 和分层匹配。盒内可达 goal 使用当前图距离，盒外目标只使用当前可达出口引导。接口保持原始第一步速度输出。

RViz 直接加载原 Light 的 `Entrance/config/local_cost.rviz`，保留原目标交互、机器人、LIO 感知盒、cost 和青色 SCAN 占用显示。SCAN 的感知节点与工作区桥继续运行，导航输入隔离且不启动 SCAN 控制器，`/cmd_vel` 仅由 MPPI 发布。

机器人初始所在格缺测时，直接复用封存 CostNav-MPC 的 `ObservedTerrain` 与单向 `with_start_connection`，代码位于 `plan_env/`，来源和校验值记录在 `plan_env/SOURCE.json`。半径 **1 m**，机身参考高 **0.32 m**，接入点高度窗 **0.12 m**，连接查询容差 **0.08 m**，参数从原 `Entrance/config/real/costnav.yaml` 读取。接入点必须有真实邻接，地图更新时保持同一接入点，实际进入原有支撑图后结束豁免，之后不因换 goal 或缺测再次开启。私有连接使用原版的虚拟边代价，不把发布的点云改为零。青色线标出接入段，`/entry/mppi/status.start_exemption` 记录状态。

在线状态衔接同样复用原 CostNav 的 `motion_state`：位置和 yaw 始终取实测值，上一轮执行速度以 **5%** 实测反馈修正，静止初值死区 **0.03 m/s**。没有上轮有效执行或请求超过 0.4 s 时回到实测初值。它解决每轮从接近零速度重新积分的问题，不设最低速度，MPPI 采样与目标函数保持原实现。status 的 `motion_state` 同时记录实测和规划速度。

## 可选全局 Path 读取（EGO／SCAN local target）

`Entrance/config/local_planners.yaml` 的 `mppi` 控制此功能。当前部署使用 `reference_mode: global_path`，订阅 `global_path_topic`（默认 `/pct_path`），等待上游完整全局路线。设为 `direct_goal` 可独立对照原人工目标模式。启动仍用原 `total_terminal.sh --planner costnav-mppi --flight-type 4`，不新增 flight type。

MPPI 模块读取上游路径。总入口组合独立的原生 VST＋GPMP 进程，复用已生成的 terrain-gentle Tomogram。上游路径坐标系必须如实填写，XYZ 已是机身参考高度。读取端按 TF 转换到 world，不增加 0.32/0.4 m，也不压平 Z。

复用 `common/planning/rolling_reference.py` 的三维投影与保留转角的 0.1 m 采样，采用 SCAN `RollingReference` 分支的 `getLocalTarget()` 原公式：

```text
当前实测 body XYZ → 全局路径三维投影 s
local goal = path.at(min(s + global_lookahead_m, path.length))
```

默认前视弧长 3 m。起点始终使用 `/Odometry_gazebo` 当前机器人的实测位置和速度，不要求手动提供 start，也不把全局路径第一个点当作机器人状态。局部图、风险网络、MPPI 采样、限速、盲区接入和速度发布仍为原实现。局部可达性按在线 trav_cost 判断，全局参考不授权跨越高 cost 或缺测区域。它提供滚动目标，不新增贴线评分项。

人工最终 goal 与滚动 local goal 分开。到达和终点制动还要求已走到全局路线尾段，避免 U 形路线终点靠近起点时提前停车。普通 local goal 不触发 cancel。重复路径忽略，同终点参考更新只更新采样位置，不重置控制器热启动或执行速度。新人工 goal 清空旧参考并等待匹配路径，取消清空参考，迟到的旧时间戳路径不重新激活目标。首次直接收到 Path 时，可以用其终点建立目标。

RViz 的紫色 `/entry/mppi/global_path` 显示完整路线，青色球 `/entry/mppi/local_goal` 显示实际局部目标，`/pure_path` 继续显示 MPPI 预测。status 增加 `reference_mode`、`reference_version`、`processed_reference_version`、`waiting_global_path`、`global_path_error` 和 `global_reference`（投影弧长、剩余路长、前视目标及最终到达资格）。

全局读取配置可单独传给原 MPPI Python 入口：`--config <local_planners.yaml>`。该参数便于隔离域接口检查，总入口默认读取共享配置。

```bash
OPENBLAS_NUM_THREADS=1 /home/cjh/miniconda3/envs/pure3d-ptv3/bin/python \
  -m unittest planner.mppi_planner.test.test_global_reference planner.mppi_planner.test.test_mppi
```

回归测试直接编译现有 SCAN `rolling_reference.hpp`，对照相同输入的投影与 local target，并检查 U 形、上下层重叠、TF、取消和同终点更新不重置 MPPI。数值与 ROS 接口检查不计作 Gazebo 实际执行完成。

## 空间前端与短时执行后端

在线模式先在当前局部盒的已观测支撑图中做一次树搜索。图、边权和 Z/XYZ/cost 打分由本组件的支撑图与候选模块计算，用 **16 个方向 × 2 个距离段**筛选最多 **32 个空间候选**，路线最长 **3 m**。树路径长度用向量化父节点倍增计算，只回溯筛中的端点。盒外 goal 的主要延伸路线使用本组件的局部出口场，能够先沿侧面寻找通路。没有新增跨缺测边、跨层边或连阶补点。

从空间候选中保留主延伸路线，再按路径差异选出最多 **8 条**路线，分别给 MPPI 的八组提供随路线转弯的初值。空间图随 cost/goal 和起始节点更新，图和相同查询复用缓存。后端仍编码一次、采样 **512 条 × 2 轮**，预测 **2 s**，每轮只执行首个 **0.1 s** 的速度。空间候选更新不清空正在延续的运动状态和 MPPI 热启动序列。网络只查询短时预测覆盖的位置，3 m 空间候选使用实际 trav_cost 图评分。

局部出口与人工 goal 分开处理。局部出口用于滚动距离场，不使用人工 goal 的 **0.5 m** 终点制动区或终点速度惩罚。仅在距可用前缀末端不超过原接入查询容差 **0.08 m** 时执行已验证的制动，状态为 `prefix_braking` / `waiting_prefix_cost`，保留人工 goal。新 cost 延长前缀后重新出轨迹。人工 goal 的距离按完整 XYZ 计算，只有进入其 0.5 m 区域才进入终点制动，前端仍要求实际低速保持 0.5 s 后 cancel。状态额外记录 `planner_goal_kind`、`manual_goal_error_m`、`prefix_error_m`、`prefix_exhausted` 和 `stop_reason`。

RViz 原候选显示中，蓝色细线与端点球表示空间前端，黄色轨迹表示选中的时间预测。`/pure_path` 仍为原 2 s 预测，新增 `/entry/mppi/execution_path` 显示本轮下发的 0.1 s 执行参考。status 的 `light_guides` 分别记录搜索到的节点数、可选端点数、候选数、空间范围和查询耗时。

## 求解流程

```text
当前状态 + goal + cost → 编码一次
                  ↓
8 个方向分组，每组 64 条加速度 / yaw 角加速度序列
                  ↓
积分 → 运动约束与沿途 cost 检查 → 批量网络风险查询
                  ↓
各组独立指数加权更新，两轮共 1024 个随机/锚点候选
                  ↓
复查 8 个更新中心 → 在所有有效候选中选最小目标函数
                  ↓
执行第一步 yaw-only vx、vy、ωz
```

每轮随机/锚点采样数为 512，两轮更新后额外评价 8 个中心。上一轮控制序列、8 个方向的未扰动初值与制动序列参与候选。跨组不平均。无有效采样时仅执行检查通过的制动序列，无有效制动时报告数值暂停。

这是一种带投影、硬筛选和分组更新的 MPPI 式采样 MPC。它不声称等同于未经约束变换的原始路径积分控制分布。

原 MPC 的目标函数权重保留。预测距离用于风险屏障，预测 cost 用于沿程风险，VST 测地距离用于目标项。速度、加速度、jerk、角速度和角加速度分别限制为 0.8 m/s、0.6 m/s²、3 m/s³、1.2 rad/s 和 2 rad/s²。原始归一化 cost 门限为 ≤0.3。轨迹沿途检查的采样间距 ≤0.025 m。

## 离线数值入口

在工作区根目录启动独立 RViz。原封存入口仍可使用。

```bash
# 历史虚拟 odom 启动源码见 runs/entrance_archive_20261124/manifest.json
# 单分布 MPPI 对照
# 历史虚拟 odom 启动源码见 runs/entrance_archive_20261124/manifest.json groups:=1
```

默认域 190。拖动粉色 GOAL，松开后从当前虚拟状态开始运动。保留 Cancel and brake、Reset virtual robot。速度只发布到 `/entry/cost_mppi/interactive/command`。`prediction` 是选中时域，`trace` 是已执行轨迹，`candidates` 分色显示最多三个不同分支，并标注长度、目标进展、风险、最小预测风险距离及分数。

采样配置为 `mppi_opt.controller.Options`，运动参数读取封存 `cost_mpc.config.Config`。`min_risk_distance` 是网络预测的风险距离，不作为精确几何净空。`accumulated_risk` 是该候选的预测 cost 时间积分，`raw_cost_integral` 是实际数值轨迹的原始 cost 时间积分。

Python 组件接口与原控制器相同：`CostMPPI(model, scene, cfg=Config(), options=Options())`，`solve(state, goal, goal_field)` 返回下一步 `State` 和诊断字典。通过 `reset(goal_version)` 清除旧采样分布，保留上游传入的状态。状态和坐标约定与封存版一致，方向和速度使用世界 XY，输出 command 转为当前 yaw 下的机身速度。

公共导入保持为 `from planner.mppi_planner import CostMPPI, Options`。直接模块入口使用分类后的包名，例如 `python -m planner.mppi_planner.plan_manage.gazebo --help`，也可使用统一命令 `python -m planner.mppi_planner gazebo --help`。

## 定量对照与定期可视化

```bash
PY=/home/cjh/miniconda3/envs/pure3d-ptv3/bin/python
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/cost_mppi_mpl "$PY" \
  -m planner.mppi_planner.scripts.evaluate \
  --output runs/planner/cost_mppi_20261123/comparison_full --resume

OPENBLAS_NUM_THREADS=1 "$PY" -m unittest planner.mppi_planner.test.test_mppi
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/cost_mppi_mpl "$PY" \
  -m planner.mppi_planner.scripts.report \
  --folder runs/planner/cost_mppi_20261123/comparison_full
```

顺序比较单分布 MPPI 与 8 分组 MPPI。历史 SLSQP 报告保留作只读记录。默认使用现有 4 条验证路线、原长单目标和 10 组固定种子的全图绕障查询。新增查询必须全局可达、测地距离在 4–12 m 内，并且直线经过高 cost 区域。

每 50 个控制步（5 秒数值时间）生成 `progress/step_*.png` 和 `latest_progress.png`。每条路线完成或失败后生成 `trajectory.png`。图显示执行轨迹、风险方向、当前不同候选、实际 vx/vy 和已确认到达时刻。全部候选和分阶段耗时也保留在 JSON/JSONL 中。

`summary.json` 汇总到达、停滞、原始 cost 越界、速度/jerk 和求解 P50/P95。编码、积分、检查、网络查询、评分、分布更新、选轨分别计时，网络查询不重复计入评分。总计时还包含制动候选准备。地图准备、绘图和日志 I/O 单独处理，ROS worker 往返时间另记为 `ipc_roundtrip_ms`。同时报告首次求解耗时。

`--resume` 仅复用模型、地图和控制器源码指纹一致的已有路线结果。模型、地图和源码变动后应使用新的输出目录或重跑对照。

## terrain-gentle 全局路径预览与 P 启停

运行场景仅保留 terrain-gentle。总入口在 2→2→7 后自动发送一次 P（command 11）缓停，再启动 LIO、cost 和独立全局规划终端。拖动原 interactive GOAL 后，原生 VST A*＋GPMP 发布 /pct_path，MPPI 继续预览局部候选，但 /cmd_vel 保持零。按键盘终端的 P 恢复执行，再按 P 可缓停。暂停期间不把预览速度积累为已执行状态。

单独启动全局规划器使用 `ros2 launch Entrance/launch/sim/global_path.launch.py`，起点来自机器人 /Odometry_gazebo。地图缓存由 `common.planning.prepare_vst_reference` 从 terrain-gentle 网格生成，不读取旧 terrain 的 VST。

### 在线速度连续性诊断

本组件的空间候选用于初始化 MPPI。候选线存在不代表本轮 MPPI 已选中可执行速度。空间引导点先匹配本轮 Tomogram 的低 cost、可达、同层节点，XY 匹配范围为一个 0.1 m 网格，Z 范围为 0.12 m。匹配失败时继续使用本轮已经验证的原生局部路线，不因可选引导点失败而丢弃有效路线。没有有效路线时保留原停车行为。

`/entry/mppi/status` 增加 `guide_match`、`command_gate`、结果的仿真/墙钟年龄和 `worker_in_flight`。`publish_result` 表示发布本轮求解指令，`result_sim_timeout` 表示超过原有 0.35 s 仿真时间限制，`waiting_current_goal_result` 表示等待新 goal 的结果。后台计算期间仍可发布有效期内上一轮结果。此项修复不放宽 cost 门限、结果超时或速度约束。

## 分阶段耗时分析

```bash
PY=/home/cjh/miniconda3/envs/pure3d-ptv3/bin/python
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mppi_profile_mpl "$PY" \
  -m planner.mppi_planner.scripts.profile_runtime \
  --run outputs/entry_local/terminal_20261124_162518_210653 \
  --output outputs/profiling/mppi_20261124_detailed --repeats 12
```

工具按前端重启边界选择最后一段在线控制记录，分别统计 Tiny cost 与 cost→指令。`report.md` 是独占耗时账本。**父项总计只作参照，子项不再与父项一起相加。均值可加总，P50/P95 不能相加。** 每次测量都检查独占分项之和与总时间一致。

- `control_hierarchy.csv`、`cost_hierarchy.csv`：包含总时间、父子关系、原始计时字段。
- `control_exclusive.csv`、`cost_exclusive.csv`：互不重叠的分项与均值占比。`*_ledger_samples.csv` 保留每次测量，便于重新核对。
- `worker_fresh_map_tree.txt`、`worker_cached_map_tree.txt`：离线 worker 调用树，列出包含时间、独占时间和调用次数。`*_calltree.csv` 补充分布与源码位置。同一函数在不同父项中分别统计。
- `detailed_breakdown.png`：在线控制、在线 cost、新图复算和缓存复算各自的独占均值，不混合统计范围。
- `online_timer_fields.csv` 保留包含关系尚未展开的原日志字段，仅作检索。`worker.prof`、`cprofile.txt` 是单独运行的函数分析，不进入耗时表。

快照复算进一步拆分连边去重、节点与连边采样 KD-tree、图导出与稀疏矩阵、噪声采样、控制投影、积分、约束检查、沿途 cost 查询、网络编码/查询、分布更新和最终选轨。已有 `tracking_diagnosis` 的四份快照用于新图和缓存复算，逐次检查指令和预测轨迹不变。探针只在离线进程内插入，生产规划文件不改动。另记录未加细粒度探针的参考时间，便于检查测量开销。

发布部分可独立重放消息构造和 CDR 序列化，仍不创建节点、不发布控制：

```bash
source /opt/ros/humble/setup.bash
export PYTHONPATH="/home/cjh/Pure3D_ws:$PYTHONPATH"
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mppi_profile_mpl /usr/bin/python3 \
  -m planner.mppi_planner.scripts.profile_publication \
  --output outputs/profiling/mppi_20261124_detailed --repeats 12
```

该步骤读取前一步生成的 `publication_fixture.json`，直接执行 `gazebo.tick` 中原有发布语句，用 CDR 序列化代替 DDS 发布。`publication_report.md`、`publication_summary.csv` 和 `publication_breakdown.png` 分别展示预测轨迹、历史 trace、空间候选、MPPI 候选、HUD 和 JSON 状态的构造与序列化时间。轨迹由记录位置重建，该离线测量不含 DDS、RViz 渲染和在线并发负载。

其他运行只分析日志时加 `--logs-only`。在线日志中没有的内部边界不反推，父项减已知子项的差额明确标为未细分余项。历史 `encoding_s` 没有单独区分 PTv3 的编码器与解码器。cost 和控制两段日志也不能拼成一条实测端到端 P95。

已有数据可独立重绘中文图表，不重跑推理或仿真：

```bash
MPLCONFIGDIR=/tmp/mppi_profile_mpl python3 -m planner.mppi_planner.scripts.plot_timings \
  --input outputs/profiling/mppi_20261124_detailed
```

输出在输入目录的 `plots/`，包含在线独占耗时、新图/缓存 worker 对照、发布构造与序列化三个图组，同时保存 PNG 和 SVG。在线图分别标出均值、P50 和 P95，worker 图用可加总的独占均值。

## 在线执行与可视化解耦

沿用 `total_terminal.sh --scene terrain-gentle --planner costnav-mppi --flight-type 4`。总入口仍完成站立、RL、P 暂停、LIO、Tiny cost 和原生 VST 全局规划的顺序启动。

- `plan_manage/gazebo.py`：轻量任务/FSM、输入和全局参考。worker 完成后通过 guard condition 通知主线程，不再等 50ms timer 领取结果。
- `plan_manage/physical_worker.py`：保留地图准备、本组件空间引导和 MPPI。增加带时间的选中控制序列输出与实际执行反馈。
- `plan_manage/src/trajectory_server.cpp`：独立 20Hz 执行器，唯一 `/cmd_vel` 发布者。按 ROS 时钟推进序列，以最新 yaw 转换世界 XY 速度。
- `visualization/visualization.cpp`：独立低频显示节点与可复用共享库。路径、历史 trace 和 Marker 不在 FSM 回调里组装。[独立调用接口](visualization/README.md)。

执行包包含状态时刻、`dt`、世界系预测位置/速度/加速度、yaw 角速度、原配置限幅、目标/cost 版本和起止计时。网络权重、512 样本、8 组、两轮迭代、评分、速度/加速度/jerk/角速度限制保持原配置。执行适配器在换包时保留当前速度/加速度状态，热启动按实际经过时间移位。新包轻微超前于执行器时钟时，继续执行同目标的旧包，等到新包起点再切换。

原来的 odom 1s、cost 2s、结果 0.35s 仿真时间/2s 墙钟有效期，以及初始近身接入和取消条件继续生效。暂停、版本不匹配或过期时仍发布零指令。ROS 时钟停止不消耗控制步。门控停车与正常滚动换轨的连续性分别记录。

新增运行记录：

| 文件 | 内容 |
|---|---|
| `command_history.jsonl` | 每一次真实速度发布的单调时钟、ROS 时钟、指令与实测速度、plan ID 和门控原因 |
| `plan_latency.jsonl` | 每个实际执行过的规划，提交到对应速度的响应和细分阶段 |
| `control_latency.jsonl` | 每个新 cost 首次实际执行的响应，兼容原统计边界 |
| `planner_responses.jsonl` | worker 所有响应及优化器内部各阶段时间 |
| `fsm_timing.jsonl` | 轻量调度回调的实际墙钟耗时 |
| `visualization_timing.jsonl` | 独立 C++ 可视化的各项时间 |
| `runtime_processes.json` | C++ 执行器和可视化的进程及二进制路径 |

```bash
# 编译与纯 C++ 时间推进/限幅检查
source Entrance/shell/_internal/sim_env.bash
export PYTHONPATH="/home/cjh/Pure3D_ws:$PYTHONPATH"
python3 -m planner.mppi_planner.plan_manage.native_runtime
ctest --test-dir .cache/mppi_runtime_build --output-on-failure

# 隔离 ROS 接口检查，不连接控制域 0
ROS_DOMAIN_ID=185 python3 -m planner.mppi_planner.scripts.check_runtime_ros

# 当前运行或封存日志的在线统计
MPLCONFIGDIR=/tmp/mppi_profile_mpl python3 -m planner.mppi_planner.scripts.report_decoupled \
  --input outputs/entry_local/<run>/mppi --output outputs/profiling/<report>
```

原 `scripts.profile_runtime` 检测到 C++ 命令日志后会转入新在线统计，不再套用旧 Python tick 的可视化计时边界。旧 Python 发布代码的 AST 重放工具只适用于迁移前的归档源码，不代表当前 C++ 节点。

## 公共起点接入

首次近身盲区接入使用 [common.planning.start_access](../../common/planning/docs/START_ACCESS.md)。旧锚点失效且机器人仍在起点附着范围内时，可在原 1 m 半径、0.12 m 高度范围内重选。普通地图更新重绑定当前节点 ID，保持有效锚点。接入完成后不因新 goal 重开。status.start_exemption 保留等待原因、地图版本、锚点和重选次数。模型、发布 cost 和速度限制保持原值。

## 独立性检查

`mppi_opt/config.py`、`cost_field.py`、`braking.py` 和 `plan_env/{fields,distance_teacher,geodesic_teacher}.py` 是本 planner 自己维护的实现。`plan_env/support_graph/` 包含独立的支撑图、候选算法及原生源文件。三个 planner 之间不存在运行时导入、继承或启动调用。历史来源保存在维护记录中。

地图数据类型、原生编译和 ROS 消息转换使用 `common/` 的基础工具，这些工具不导入 planner。运行资源仍由 `plan_manage/resources.py` 指定，checkpoint 和地图需另外准备。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m unittest planner.verification.independence
```
