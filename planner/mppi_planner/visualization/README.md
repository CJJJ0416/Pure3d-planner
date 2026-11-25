# 独立 C++ 可视化接口

路径、历史轨迹、局部目标、候选 Marker、文字和状态消息统一由 `visualization.cpp` 组装。该模块不调用网络、不建图、不发布 `/cmd_vel`。默认 2Hz 发布，历史轨迹仅在显示时采样至最多 2000 点。完整实际位姿与速度保留在执行器的 `command_history.jsonl`。

`visualization/include/costnav_mppi/visualization.hpp` 提供可复用接口：

```cpp
costnav_mppi::Visualization view(node, output_directory);
view.setContext(context_json);          // goal / version / mode / cost freshness
view.setPlan(plan_json);                // predicted / candidates / spatial paths
view.setExecution(execution_json);      // actual command / odom / sequence progress
view.setGlobalReference(reference_json);// {points: [[x,y,z], ...], version: ...}
view.appendOdometry(odom);
view.publish();                         // caller chooses when to publish
```

这些调用由调用方的同一个 executor 串行调用。`set*` 仅替换缓存，`publish()` 才组装并发送 ROS 消息。CMake 的 `mppi_visualization` 是独立共享库目标。独立节点 `mppi_visualization_node` 用同一个实现订阅以下接口：

| 输入 | 类型 | 内容 |
|---|---|---|
| `/entry/mppi/context` | std_msgs/String JSON | 当前目标版本、模式、cost 状态 |
| `/entry/mppi/plan` | std_msgs/String JSON | 本次规划、候选与局部目标 |
| `/entry/mppi/execution` | std_msgs/String JSON | 执行器的指令、odom 和时间进度 |
| `/entry/mppi/global_reference` | std_msgs/String JSON | 全局参考点和版本 |
| `/Odometry_gazebo` | nav_msgs/Odometry | 世界系实际位姿，用于历史轨迹 |

输出保留现有 `/pure_path`、`/entry/mppi/execution_path`、`/entry/mppi/trace`、`/entry/mppi/global_path`、`/entry/mppi/local_goal`、`/entry/mppi/candidates`、`/entry/local/candidate_paths`、`/scan/optimal_list`、`/entry/mppi/state` 和 `/entry/mppi/status`。

总入口自动管理这个节点。单独使用时：

```bash
source Entrance/shell/_internal/sim_env.bash
export PYTHONPATH="/home/cjh/Pure3D_ws:$PYTHONPATH"
python3 -m planner.mppi_planner.plan_manage.native_runtime
.cache/mppi_runtime_build/mppi_visualization_node \
  --ros-args -p use_sim_time:=true -p output:=/tmp/mppi_visualization
```

库与节点只在 C++ 源码、头文件或 CMake 配置变化后重新构建。在线分阶段耗时输出为 `visualization_timing.jsonl`，包含路径、历史轨迹、Marker 和状态/日志的独占时间。
