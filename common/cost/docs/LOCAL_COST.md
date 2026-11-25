# 局部观测盒与定时 cost

局部 cost 独立于导航运行。每帧接收 `/faster_lio/cloud_registered`，完成坐标注册后维护稳定观测上下文，再通过 CUDA KNN、PTv3/Utonia 和 cost head 发布 `trav_cost`。输入不读取累计 PCD，也不建立时间 node。

## 启动与配置

日常使用唯一总入口：

```bash
cd /home/cjh/Pure3D_ws
./Entrance/shell/total_terminal.sh
```

总入口按就绪状态依次打开 Gazebo、键盘、Faster-LIO、cost 和全局 VST 五个终端。机器人自动站立、进入 RL 并暂停。你在 RViz 拖动 `end_pos`，检查全局路径后在键盘终端按 P 开始运动。再次按 P 暂停。

默认场景 terrain-gentle，Tiny best49，CUDA KNN，CostNav-MPPI，原生 VST A* + GPMP 全局参考。ROS 域从 `Entrance/config/startup.yaml` 读取，当前为 197。所有组件使用同一 ROS 域及传输设置。

单独调试 cost：

```bash
cd /home/cjh/Pure3D_ws
source Entrance/shell/_internal/sim_env.bash
ros2 launch Entrance/launch/sim/cost.launch.py model:=tiny rviz:=false
```

`model:=small` 选择 Small best56，`rviz:=true` 单独打开显示，`config:=/绝对路径/配置.yaml` 选择配置。单项 cost 启动只替换本工作区、同一 ROS 域的旧 cost 会话。在其终端按 Ctrl+C 只停止该会话。

| 用途 | 配置或入口 |
|---|---|
| 仿真预测、盒子、模型、KNN | `Entrance/config/local_cost.yaml` |
| 真机预测 | `Entrance/config/real_bag.yaml` |
| 真机启动 | `Entrance/launch/real/cost_real.launch.py` |
| SCAN 占用与局部优化 | `Entrance/config/scan.yaml` |
| 全局参考与规划话题 | `Entrance/config/local_planners.yaml` |
| MPPI 起点接入与运动限制 | `Entrance/config/real/costnav.yaml` |

完整启动与排障见 [Entrance](../../../Entrance/README.md)。SCAN 保留为显式选择的对照，MPPI 与 SCAN 只启动一个速度发布链路。SCAN 自身优化器使用原有占用图，cost A* 可通过 `/pure_path` 为它提供参考。

## 仿真与真机坐标注册

仿真默认 `registration_mode: gazebo_truth`。局部盒子由 `/Odometry_gazebo` 的 world/base 位姿维护。每帧 LIO 注册扫描按其时间戳配对 Gazebo 真值和已经修正安装外参的 `/faster_lio/Odometry`：

```text
T_world_camera(t) = T_world_base(t) × inverse(T_camera_body(t))
p_world = T_world_camera(t) × p_camera_init
```

保留 LIO 单帧去畸变结果，使用完整姿态移除该帧的 LIO 绝对位姿偏差。该注册发生在累计地图和 KNN 之前，因此编码、规划与显示使用同一份 world 几何。现有 world → map → camera_init → body TF 树不变，安装外参不重复应用。

两路位姿匹配相同时间戳，或对前后帧作平移/四元数插值。`registration_wait_s: 0.3` 限制等待 wall 时间，`registration_max_gap_s: 0.2` 限制插值间隔。缺少配对时丢弃扫描，不用最新位姿代替历史位姿。逐帧变换记录在 `registration_history.jsonl`。

真机独立配置使用 `registration_mode: lio_static`，继续读取 `/faster_lio/Odometry` 和固定 `world ← camera_init`。实机 launch 可通过 `frame` 参数指定输出规划坐标系。静态锚定改变时接收端报告错误，要求重新建立局部会话。

更换注册方式必须新建 cost 会话并重新累计。`/faster_lio/cloud_registered` 保留原始 LIO 估计，用 `/entry/local/cloud` 或 `/entry/local/rviz/cloud` 检查实际用于预测的注册几何。

## 局部地图与推理

- **观测盒。** 世界轴向 6×6×5 m，位置按 0.05 m 网格定位，任一轴移动达到 0.2 m 后滑动。边界通过 `/entry/local/box` 发布，独立于 SCAN 感知盒。
- **稳定上下文。** C++ 稀疏哈希保留每个 0.05 m 世界体素的首个真实 XYZ。输出 ROI 涉及的 4×4×3 m core 各外扩 1 m context。共同 core 的已观测上下文保持，淘汰区域重访时重新观测。默认最多 500000 体素，超限报告错误并清空有效输出。
- **KNN。** 默认常驻 GPU worker 使用 CUDA 精确近邻。排除自身后，同时满足“16 近邻均距超过总体均值加 2 倍总体标准差”和“0.15 m 内其他点少于 3 个”才删除。上下文与查询点同步筛选，`backend: cpu` 可使用 KD-tree。[实现与对照](../../../utils/Filter/docs/KNN_FILTER_COMPARE.md)。
- **编码。** 过滤后按 core 编码，未改变的输入复用缓存。Tiny/Small 分别使用对应 checkpoint，启动时记录校验值，运行期间权重固定。
- **输出。** 将预测映射回保留的原始查询点，维持其 XYZ 与点序。当前不补点、不膨胀，不通过射线清理历史观测。

接收端持续累积扫描，每次最多一个推理任务。定时器合并地图变化，不排队提交旧版本。`period_s: 0.25` 是检查周期，cost 按实际完成速度发布。

## 固定世界整数网格

在线统一使用 `world_grid_v1`，没有 legacy/fixed_block_v1 运行切换。整数格按 `floor(XYZ / h)` 计算，`h = grid_size / scale`，再减去与全部池化步长乘积对齐的块偏移。当前 Tiny 的 h 为 0.02 m，四级池化对齐为 16。公共点的整数格与父体素归属保持固定。

连续坐标特征仍沿用 checkpoint 的中心化，序列化深度沿用模型配置。缓存签名包含实际编码点集、模型校验值、预处理版本和网格定义。训练缓存接口继续保留原输入契约。

固定网格改善了已定位的虚高，但七快照中窄通道高代价漏判率增加 5.12 个百分点，准确性门限尚未全部通过。详细消融见 [网格验证报告](../../../runs/planner/grid_fix_cleanup_20261124/REPORT.md)。

## 发布与有效期

| 话题 | 内容 |
|---|---|
| `/entry/local/box` | 配置位姿源维护的世界轴向观测盒 |
| `/entry/local/cloud` | 实际用于预测的盒内观测 XYZ |
| `/entry/local/cost_cloud` | XYZ + `trav_cost` |
| `/entry/local/knn_removed` | 被 KNN 删除的点 |
| `/entry/local/status` | 来源、版本、有效性、配对与分阶段耗时 |
| `/entry/local/rviz/cloud` | 降采样几何 |
| `/entry/local/rviz/cost_cloud` | 降采样 cost，绿低红高 |

显示默认上限 30000 点、0.1 m 体素、最高 1 Hz。显示降采样不改变推理精度和完整 cost 话题。

位姿默认超过 0.5 s、注册扫描超过 1 s 没有新输入即失效。重复时间戳或停止的仿真时钟不延长有效期。预测结果也受 `max_result_age_s` 限制。失效时清空 cost 显示和有效输出。

静止且几何版本不变时，每秒最多 2 次发布有效缓存。`cache_refresh_history.jsonl` 与真实推理的 `prediction_history.jsonl` 分别记录，缓存发布不增加编码次数。导航或 SCAN 优化阻塞不暂停本模块。

## 输出与计时

最新完整会话由 `outputs/entry_local/current_run.txt` 指向，单项 cost 会话由 `current_cost_run.txt` 指向。后者包含 `local/`、`monitor/`、日志和配置快照。

| 文件 | 内容 |
|---|---|
| `local/config.yaml`、`model.json` | 实际配置、checkpoint 与编码器信息 |
| `local/frames.json` | 固定锚定或逐帧配对注册的来源说明 |
| `local/registration_history.jsonl` | 仿真逐帧变换与配对等待 |
| `local/status.json` | `box_source`、输入年龄、有效性、错误 |
| `local/prediction_history.jsonl` | 真正推理的版本、编码次数、阶段耗时与延迟 |
| `local/cache_refresh_history.jsonl` | 独立的缓存发布记录 |
| `monitor/summary.json` | P50/P95、接收与发布统计 |

完整 cost 延迟从 Entry 注册扫描回调进入计时，直到 cost publish 返回，不包含原始雷达和 Faster-LIO 处理。`pipeline_s` 仅表示提交快照到取回结果。对照速度时须区分这两种口径和实际输入点数。

退出保存累计几何、上下文、原始/保留查询点、KNN 掩码和可用 cost。预测是否覆盖最终几何由 `latest_prediction.json` 的版本标记判断。

## 已停用功能与历史结果

在线已移除连阶补点和额外跨空洞连接。旧会话的 `step_completion` 配置会被清除，兼容状态字段固定标记 `enabled: false`。旧补点实现及其实验测试已从工作源码移出，保存在 `outputs/maintenance/runtime_cleanup_20261125/retired_completion.tar.gz`，历史点云与 before/after 结果仍保留。

[真机说明](../../../docs/REAL_WORLD_SETUP.md)、[bag 工作流](../../bag_tools/docs/BAG_WORKFLOW.md)、[整图工具](WHOLE_MAP.md) 提供各自的独立入口。原始双输出和模拟评分对照见 [SCORE_COMPARE.md](SCORE_COMPARE.md)，这些离线实验不接入当前发布流程。
