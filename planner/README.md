# Pure3D 独立规划器

当前采用 [CostNav-MPPI](mppi_planner/README.md)。新路线学习组件已停用，保留源码和已有实验结果供查阅，不继续训练或接入在线控制。

| 组件 | 本组件维护的实现 | 入口 |
|---|---|---|
| [Light Planner](light_planner/README.md) | 支撑面、图搜索、候选选择和样条/GPMP 优化 | `python3 -m planner.light_planner.plan --help` |
| [CostNav-MPC（停用实验）](costnav_mpc/README.md) | 保留路线学习与分层价值实验记录 | `python3 -m planner.costnav_mpc --help` |
| [CostNav-MPPI（当前方案）](mppi_planner/README.md) | 自身支撑图、空间引导、固定风险网络、八组采样与独立轨迹执行 | `python3 -m planner.mppi_planner --help` |

三个 planner 为同级独立组件，各自持有算法、配置类型和模型实现。禁止相互导入、跨 planner 继承或通过子进程启动另一个 planner。输入可使用相同的点云、位姿或外部参考路径，公开启动与导航配置继续由 `Entrance/` 维护。

`common/` 提供点云 I/O、地图容器、外部 VST 接口、原生编译和消息转换等基础工具，基础工具不反向依赖这三个 planner。模型文件和运行数据继续沿用各组件的资源配置。

在数值 Python 环境中验证边界：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m unittest planner.verification.independence
```

该检查禁止加载另外两个 planner，再分别导入并运行当前 planner。ROS 适配器单独使用系统 ROS Python 检查。
