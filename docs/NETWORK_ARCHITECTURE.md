# Pure3D 当前网络与在线数据流

更新日期：2026-11-25。

当前感知链路为 **Faster-LIO → 稳定已观测上下文 → KNN 几何过滤 → PTv3 / Utonia → Adapter + FiLM + CostHead → 局部代价点云**。KNN 在编码前筛选几何点，网络为保留的观测点预测机器人条件化代价，下游规划器读取 `trav_cost`。

![Pure3D 当前网络与在线数据流](figures/network_architecture.png)

[矢量版](figures/network_architecture.svg)与 [DOT 源文件](figures/network_architecture.dot)表达相同的模块关系。图中实线表示在线数据流，橙色虚线表示训练监督。

## 在线局部预测

1. **注册与坐标转换。** `/faster_lio/cloud_registered` 提供 `camera_init` 中的单帧注册扫描。仿真按同时间戳的 `T_world_base × inverse(T_camera_body)` 重新注册，由 `state_from_gazebo` 提供绝对位姿与局部盒中心。真机独立配置仍使用 LIO 及固定 `world ← camera_init`。输出盒为世界轴向 `6×6×5 m`。
2. **稳定上下文。** 以 `0.05 m` 体素保留真实观测坐标。编码使用 `4×4×3 m core + 1 m context`；输出盒覆盖的各 core 均保留其完整已观测上下文，halo 参与编码，输出限定在盒内。
3. **KNN 几何过滤。** 仿真默认在常驻 cost worker 内使用 CUDA 三维网格做精确近邻查询。仅当一个点的 **16 近邻均距超过全体均值 + 2 倍总体标准差，且第 3 近邻距离大于 0.15 m** 时删除该点。第二个条件等价于半径内其他邻居少于 3 个，可复用同一次查询。保留掩码同步应用到上下文与 ROI，参数由 `Entrance/config/local_cost.yaml` 的 `knn_filter` 管理，`backend: cpu` 可使用 KD-tree。
4. **几何编码。** 常驻 GPU worker 编码过滤后的上下文。PTv3 / Utonia 经多尺度 upcast 提取特征，以 inverse 索引关联回输入点；Tiny 和 Small 的特征维度分别为 486 和 972。编码器及 cost head 从对应 checkpoint 加载，推理时权重固定。
5. **条件化代价。** Adapter 将特征映射到 256 维；四维机器人条件经尺度归一化生成 FiLM 参数，对特征作 `(1 + γ) ⊙ F + β` 调制。CostHead 经 sigmoid 输出 `[0,1]` 代价。条件顺序为 `[clearance_min, slope_max, step_max, stand_ratio]`，当前在线配置为 `[0.5, 0.4, 0.2, 0.0]`。
6. **逐点输出。** 按代表点和查询索引回映射代价，`/entry/local/cost_cloud` 发布盒内保留观测点的 XYZ 与 `trav_cost`，保持 world 坐标。显示点云单独降采样。

缓存按各 core 的实际编码输入复用：上下文变化时重新编码并预测，输入相同时复用结果。KNN 改变输入点集后，预测使用更新后的上下文。

当前在线链路输出保留观测点的代价，未观测区域保持未知；旧图中的学习式 FilterHead、重建解码器与 GeometryHead 已移出该链路。

## 路径与控制

在线代价点云支持以下两种规划接法，由启动参数选择。人工目标沿用 InteractiveMarker 的 `/scan/goal`。

- **CostNav-MPPI。** `--planner costnav-mppi --flight-type 4` 使用在线 cost、机器人 odom 和全局参考路径进行局部规划。当前 `reference_mode: global_path` 由独立的 VST A* + GPMP 读取已有 Tomogram 生成 `/pct_path`；局部可达性由在线 `trav_cost` 判断。分组 MPPI 输出短时轨迹，C++ 轨迹执行节点发布 `/cmd_vel`。
- **SCAN。** 模式 4 在目标位置改变时触发 cost-cloud A*，严格采用 `0 ≤ cost < 0.8`，无可用路径时停车。A* 经 `/pure_path` 交给 SCAN，SCAN 使用自己的占用图和局部 B-spline 优化持续重规划。A* 的 cost 上限用于参考路径搜索，SCAN 轨迹仍由其原有局部约束优化。重规划采用共享 `0.5 s` 墙钟预算，在循环和阶段边界检查超时。

静态规划工具保留 `dc` 与 `surface` 后端及 A* → GPMP，用于独立比较。MPPI 的全局参考、在线局部代价和静态规划结果按各自数据来源记录。

## 代价模型训练

Traversability 使用 VST Tomogram 查询位置及 `cost / 50` 标签，学习 `[0,1]` 归一化地形代价。教师与学生共享四维机器人条件的对应关系，教师 `interval_free` 固定为 `0.5 m`，详见[参数映射](TEACHER_STUDENT_PARAMETERS.md)。

Adapter、FiLM 与 CostHead 按训练配置学习；编码器采用对应实验的冻结或解冻策略。在线推理加载训练得到的编码器和任务头，并固定其参数。KNN 使用几何规则生成保留掩码，无需训练标签。

模型效果、静态规划可达性和机器人实际执行分别记录。

## 实现位置

- [Entry 接口与模块](../common/README.md)
- [局部 cost 与 KNN](../common/cost/docs/LOCAL_COST.md)
- [在线编码、缓存与逐点映射](../common/cost/predict.py)
- [Adapter、FiLM 与 CostHead](../utils/Traversability/models/sliced.py)
- [CostNav-MPPI](../planner/mppi_planner/README.md)
- [纯 A* 跟随](../common/planning/docs/PURE_PATH_FOLLOW.md)
- [Traversability 训练与推理](../utils/Traversability/README.md)
- [KNN 杂波过滤](../utils/Filter/README.md)
- [真机安装与迁移](REAL_WORLD_SETUP.md)
