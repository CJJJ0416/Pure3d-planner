# Pure3D 启动说明

日常使用一个总入口，默认运行 terrain-gentle、Tiny、CUDA KNN、固定世界整数网格预处理、CostNav-MPPI，以及原生 VST 全局参考。

```bash
cd /home/cjh/Pure3D_ws
./Entrance/shell/total_terminal.sh
```

总入口先清理本工作区、同一 ROS 域的旧会话，再依次打开 Gazebo、键盘、Faster-LIO、cost、全局 VST 五个终端，按实际就绪状态等待。完成后机器人已站立、进入 RL 并暂停。在 RViz 用 Interact 拖动 end_pos，检查全局路径，再在键盘终端按 P 开始运动。P 可再次暂停。

## 集中配置

| 内容 | 文件 |
|---|---|
| 默认场景、规划器、ROS 域 | `config/startup.yaml` |
| 地形、world、出生点 | `config/scenes/terrain-gentle.yaml` |
| 在线代价、盒子、模型、KNN | `config/local_cost.yaml` |
| 全局参考、MPPI 话题 | `config/local_planners.yaml` |
| 仿真安装外参和 LIO | `config/sim/frames.yaml`、`config/sim/faster_lio.yaml` |
| MPPI 起点接入与运动限制 | `config/real/costnav.yaml` |
| SCAN 对照 | `config/scan.yaml` |

仿真默认 ROS 域为 197，可通过 ROS_DOMAIN_ID 覆盖。各组件必须位于同一域。保留 world → map → camera_init → body 的 LIO 链。仿真局部点云逐帧用 state_from_gazebo 的 world → base 绝对位姿重新注册，盒子也跟随 base，避免 LIO 漂移传入局部地图。真机使用独立 real_bag.yaml，继续采用 LIO 静态对齐。

首次使用或 C++ 依赖变动时运行 `./Entrance/shell/build.sh`。cost 使用配置中的 pure3d-ptv3 环境。Faster-LIO 需已在 livox_ws 构建。入口负责加载本工作区仿真 overlay。

## 总入口选项

```bash
./Entrance/shell/total_terminal.sh --help
./Entrance/shell/total_terminal.sh --dry-run
./Entrance/shell/total_terminal.sh --model small
./Entrance/shell/total_terminal.sh --cost-config /绝对路径/cost.yaml
```

默认流程为原生 VST A* + GPMP 发布 /pct_path，在线 LIO + cost head 提供局部代价，MPPI 生成短时轨迹，由 C++ 执行节点独占 /cmd_vel。RViz 的 cost 使用绿低红高，规划代价门限为严格小于 0.8。

SCAN 保留为明确选择的对照。

```bash
./Entrance/shell/total_terminal.sh --planner scan --flight-type 1
./Entrance/shell/total_terminal.sh --planner scan --flight-type 4 --planner-backend light_scan
```

## 独立启动组件

需要单独调试时，在每个终端先加载同一环境。每个组件启动一次。

```bash
cd /home/cjh/Pure3D_ws
source Entrance/shell/_internal/sim_env.bash
```

| 组件 | 命令 |
|---|---|
| Gazebo、机器人、MPPI、RViz | `ros2 launch Entrance/launch/sim/gazebo.launch.py` |
| 键盘 | `ros2 launch Entrance/launch/sim/keyboard.launch.py publish_cmd_vel:=false` |
| Faster-LIO | `ros2 launch Entrance/launch/sim/faster_lio.launch.py` |
| cost 与监测 | `ros2 launch Entrance/launch/sim/cost.launch.py model:=tiny rviz:=false` |
| 原生 VST 全局参考 | `ros2 launch Entrance/launch/sim/global_path.launch.py` |

手动启动按 Gazebo → 键盘站立并切 RL → LIO → cost → 全局 VST 的顺序执行。日常操作直接使用总入口。

## 输出与排障

每次完整启动保存到 `outputs/entry_local/terminal_<时间戳>/`，最新目录由 `outputs/entry_local/current_run.txt` 指向。

| 文件 | 用途 |
|---|---|
| `startup_status.json` | 本次启动就绪与起始暂停状态 |
| `processes.json`、`stages/` | 场景、配置、进程和阶段退出原因 |
| `gazebo.log`、`lio.log`、`cost.log` | 各组件日志 |
| `cost/local/status.json` | 当前 cost 有效性、KNN 后端、错误和延迟 |
| `mppi/status.json` | 当前目标、执行门控、有效候选、停车原因 |
| `mppi/command_history.jsonl` | 实际发布指令与轨迹执行状态 |
| `mppi/planner_responses.jsonl` | 每次规划成功或失败原因 |

`startup_status.json` 记录启动时刻。运动中检查当前 `mppi/status.json` 的 `execution_paused`。若为 true，按 P 恢复。若为 false 且持续零速，检查 `stop_reason` 和规划响应。起点接入失败表示当前位置尚未匹配到可用的低代价执行节点。输入过期则检查 LIO 和 Gazebo 是否已退出。

CUDA KNN 默认开启。在线预处理统一为 `world_grid_v1`，不再提供 legacy 切换。仅固定整数格及池化边界，连续坐标特征和序列化深度沿用 checkpoint 规则。七快照复测确认虚高减轻，窄通道高代价漏判率仍有增加，完整指标见[消融与验证报告](../runs/planner/grid_fix_cleanup_20261124/REPORT.md)。

## 真机与离线工具

真机入口集中在 `launch/real/`，沿用独立的 LIO 外参、TF 和 cost 配置。使用前加载 `Entrance/shell/_internal/real_env.bash`。详细步骤见 [真机说明](../docs/REAL_WORLD_SETUP.md)。

bag 采集回放、整图处理与静态导航工具统一放在 `launch/offline/`。操作见 [bag 工作流](../common/bag_tools/docs/BAG_WORKFLOW.md) 和 [整图工具](../common/cost/docs/WHOLE_MAP.md)。

历史虚拟 odom、重复 cost 和停用的启动源码保存在 `runs/entrance_archive_20261124/`，清单记录原路径。日常入口仅使用本页列出的方案。
