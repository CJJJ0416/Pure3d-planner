# GVF V1 局部规划与速度输出

GVF 在仿真中支持人工目标和全局参考路径，由 MPPI 直接输出速度。

## A–D 数据流

```text
LIO 点云 → Cost Head → 在线 trav_cost [A] → Tomogram 支撑验证和分层
                                                  ↓
                                           合法支撑图
                              ├→ 人工 goal 或全局参考 → 目标价值和方向
                              └→ CostField 查询支撑 XYZ → 有符号风险距离 [C]
                                                  ↓
                                     目标价值和 C 软评分 [D]
                                                  ↓
                                       MPPI 采样速度 → /cmd_vel
```

| 环节 | 负责的量和决策 |
| --- | --- |
| A | Cost Head 提供在线 `trav_cost`。Tomogram 在填 slice 前验证候选踏面，支撑图按 A 准入阈值和几何条件建边。 |
| C | CostField 在合法支撑 XYZ 上查询有符号风险距离，用于避险方向和近风险软惩罚。 |
| D | 反向 Dijkstra 计算目标价值和方向。路径和速度采样沿合法支撑边展开，并用目标价值和 C 排序。 |

## 依赖边界

- **GVF 核心**维护分层图、目标价值、有符号风险距离和候选评分。核心使用普通数组和数据类。
- **GVF 适配层**处理 ROS 目标、里程计、观测快照、起步接入和执行消息。共享的起步接入、路径采样和 SCAN 占用检查通过既有接口调用。
- **速度发布者**由 GVF 执行层统一管理。盲区接入和 MPPI 跟踪共用一个 `Twist` 发布者。
- **共享代码**由其当前模块维护。新增 GVF 行为放在 `planner/GVF_planner/`。兼容性需要调整共享接口时，先在修改记录中写明理由、调用方和回归检查，再对接口拥有方做最小改动。

ROS 节点依次提交观测、处理盲区接入、调度 MPPI 并发布指令。观测组件维护 odom 和同时间戳的 cost/box。接入组件处理接入段搜索、占用放行、直行和停稳交接。速度执行组件管理异步求解及控制序列复检。两种执行方式都由节点统一发布指令和状态。[观测](../../plan_manage/observations.py) · [接入](../../plan_manage/start_access.py) · [速度执行](../../plan_manage/velocity_execution.py)

## 速度接口约定

1. 轨迹和支撑查询使用一致的规划坐标系。XYZ 轨迹保留机身高度，用于选层、跟踪和占用检查；`/cmd_vel` 发布机体系 `linear.x`、`linear.y`（m/s）和 `angular.z`（rad/s）。
2. MPPI 按配置限制机体系速度、加速度和 jerk，发布前用最新 odom 与支撑图复检命令。
3. 输入或执行历史失效、目标取消、指令失去合法支撑时，执行链停车。C 继续参与软评分。

## 当前代码与接入选择

| 入口 | 当前行为和在 V1 中的用途 |
| --- | --- |
| `flight_type=1` | 读取 RViz 人工目标 `/scan/goal`。 |
| `flight_type=3` | 读取启动入口设置的全局 `Path` 话题，采样当前前视区间内的局部目标。 |
| `--manual-goal-backend gvf_mppi` | 用 GVF 路径引导速度采样，GVF 发布 `/cmd_vel`。 |

总入口需显式选择 `--manual-goal-backend gvf_mppi`。该选项向 GVF 传入 `--cmd-vel-topic` 并跳过 SCAN 跟踪节点。现有 launch 使用的 `python -m planner.GVF_planner.plan_manage.scan_bridge` 会转发到 GVF MPPI 运行入口。现有 launch 传入的 `--scan-body-height` 仅供参数兼容，机身高度由 GVF 配置提供。 [SCAN 启动配置](../../../../Entrance/launch/sim/scan.launch.py) · [GVF MPPI 节点](../../plan_manage/gvf_mppi_node.py)

### D 的离线 MPPI 路径采样

[`sample_mppi_paths`](../../path_searching/mppi.py)默认在 1.5 m 的 XYZ 路长内采样两轮，每轮 512 条。每一步给当前节点的 GVF 方向加一个偏角，再选夹角最小的可用支撑边。每轮按 `exp(-(J - J_min) / temperature)` 加权扰动，更新后续采样中心。输出保留逐轮节点序列、分数、权重和重放后的最终采样中心路径。

候选以 GVF 方向为中心沿合法边采样，按末端 GVF 价值和累计转角评分。C 的距离和方向代价作为软惩罚。输出的 XYZ 支撑节点序列同时用于离线回放和速度 MPPI。

使用 [`plot_mppi`](../../visualization/plot_mppi.py) 对照两轮候选，并检查获选路径沿程的 C 和支撑高度。保存的实录回放见 [Cost 1819](../../visualization/cost_1819_mppi.png)。

### MPPI 速度输出

[`traj_utils/mppi_velocity.py`](../../traj_utils/mppi_velocity.py) 把 GVF 选中的支撑路径作为速度序列的初值。速度 MPPI 从最新 odom 的 XYZ、偏航和机体系速度出发。默认采样两轮，每轮 192 组，每组 12 拍，每拍 0.12 s。[`config/mppi.yaml`](../../config/mppi.yaml) 配置 `[vx, vy, wz]` 的速度、加速度和 jerk 上限、采样与航向权重、odom 话题、坐标系和机身高度。默认前向速度上限为 1.0 m/s，侧向为 0.25 m/s，偏航为 1.5 rad/s。首拍的加速度从当前 odom 速度计算，初始加速度按零处理。

[`velocity_rollout.py`](../../traj_utils/velocity_rollout.py) 生成参考速度，应用速度、加速度和 jerk 限制，并计算候选得分。速度评分使用 GVF 价值下降、向已选终端踏面的高度进展、航向误差、速度变化、侧移和转向代价，以及 C 距离的软惩罚。大角度偏差时保留原地转向候选。

[`support_motion.py`](../../traj_utils/support_motion.py) 对机身坐标系速度积分，沿支撑图合法边更新所在节点。速度预测从节点取支撑高度，历史指令在发布前用同一段积分复检。执行层按 20 Hz 刷新当前速度拍。

[`config/gvf.yaml`](../../config/gvf.yaml) 在进程启动时读取，保留支撑准入、选路前视、目标代价和 C 避险等常调参数。Tomogram 分辨率、踏面验证、目标匹配和 A 历史等高级参数取 [FieldSettings](../../config/field_settings.py) 的默认值，也可在 YAML 按原键名覆盖。反向 Dijkstra 的边代价由 XY 边长和边平均 A 决定。多个局部终端各自带有 `剩余 XY 距离 + goal_terminal_height_weight × 剩余绝对高差`，权重默认 `2.0`。原始目标的参考踏面高度取输入 goal 的 Z 减机身高度。将权重设为 `0` 可离线对照只使用 XY 的盒边或前沿目标。

`support_cost_limit` 与图上的踏面、落差和对角检查决定支撑的合法性。`risk_clearance_m` 影响软惩罚范围，`risk_direction_gain` 负责混合避险方向，`risk_path_weight` 与 `risk_velocity_weight` 分别控制路径和速度序列的风险代价。C checkpoint 的 6.4 m 编码范围、0.10 m 采样和 0.15 m 足迹沿用训练规格。速度、加速度、jerk、采样数和控制时序使用 [`mppi.yaml`](../../config/mppi.yaml)。

目标以机身 XYZ 输入，减去配置机身高度后，在 Tomogram 按 XYZ 确定目标支撑，再检查支撑的可通行性和连通性。执行层以目标 XY 和脚下的实际支撑高度簇确认到达。同一物理踏面可出现在多个 slice，判定用它的高度簇，沿用 Tomogram 的 2.5 cm 聚类距离。处于另一踏面时继续寻找合法上下楼边。目标支撑未匹配或连通性断开时，由执行状态分别报告 `mppi_unmatched_goal` 和 `mppi_unreachable_goal_support`。

盒外目标使用可达盒边，盒内目标无法直接到达时使用相邻未观测片区的可达前沿。盒内连续升降通道也可参与同一次终端比较。通道沿已确认支撑的合法边扩展，需有至少两次达到 `goal_channel_step_m` 的同向高度进展，且末端须消除至少 `goal_channel_min_gain_m` 的原始高差。当前分别取 `0.015 m` 和 `0.15 m`。入口允许先横移，GVF 将升降通道的价值向后传到入口。滚动观测按最新支撑图重算，到达仍以原目标踏面为准。

### CostHead 与执行历史

`cost_history_window_s` 默认 0.8 s，最多保留前两帧 CostHead 的观测。只对最新图与历史都合法、世界 XY 对齐且属同一支撑高度的节点平滑 A 评分。支撑点和方向边由最新帧决定，C 继续作软惩罚。

收到新速度序列前，可从上一轮的时序参考中按当前进度取下一拍。发布前用当前 odom 和最新支撑图复查接下来 0.28 s 的控制序列。有效的历史后缀也用于下一轮的采样初值，上一次指令参与接续评分。`history_window_s` 默认 0.65 s，历史不得越过序列自身的时间范围。取消目标、观测过期、历史耗尽或支撑检查失败时归零。

停车复位会更新求解代次。尚在后台运行的接入和速度求解结束后释放工作线程，其结果按旧代次丢弃。工作线程异常结束当前控制拍，下一拍可用新鲜观测重新求解。

仿真用 `--manual-goal-backend gvf_mppi` 启用，模式 1 接收人工目标，模式 3 接收全局参考。GVF 通过 `geometry_msgs/msg/Twist` 独占 `/cmd_vel`，通过 `/scan/gvf/mppi_trajectory` 提供预测路径。SCAN 节点提供目标桥接及现有的盲区接入占用检查服务。

Cost RViz 的 `GVF MPPI velocity sampling` 分组可开关七个图层。独立视图使用 [`gvf_mppi.rviz`](../../visualization/gvf_mppi.rviz)。粉点为目标场终点，金色小点为短路径末端，金线为速度预测轨迹。`/scan/gvf/status` 的 `guidance` 记录本计划的输入目标、终点类型、两个支撑点坐标和 Cost 时间戳。

### 盲区快速接入

[`start_access.py`](../../plan_manage/start_access.py) 用最新 odom XYZ 连到初始 2 m 范围内最近的低代价支撑点。首个合法支撑之前的豁免段允许通过同高度的高 A 过渡观测，仍需通过落差、凸起及 SCAN 占用检查。锚点须通过观测 A 和连通性检查，首个合法支撑之后的接入段须沿图上的合法边。[`start_drive.py`](../../plan_manage/start_drive.py) 根据机体速度上限和到锚点的剩余距离给出平移速度，按 0.8 m/s² 的制动参数临近减速。占用检查暂停时发零速，放行后继续。接上合法支撑时发零速，用下一份 odom 确认停稳后，MPPI 接管 `/cmd_vel`。

## 实现后的验证

- 按同一人工目标比较分层图选中的支撑路径、MPPI 预测轨迹和 odom 实际轨迹，覆盖平地、楼梯入口和 XY 接近但 Z 属于不同楼层的情况。
- 比较不同 C 权重下的候选排序，检查输入过期、执行历史耗尽和无合法支撑时候选与速度的发布状态。
- 核对 Gazebo 中 `/cmd_vel` 的发布者与 RL 订阅者，确认机体系方向、限速与停车行为。用 `light_scan` 作为当前行为的对照。
