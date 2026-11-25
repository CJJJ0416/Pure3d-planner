# Pure3D 文件架构

更新日期：2026-11-24。根目录：`/home/cjh/Pure3D_ws`。

```text
Pure3D_ws/
├── Entrance/                # 导航框架统一启动入口
│   ├── launch/              # sim/real 单项方案，含中文注释、Usage 和配置路径
│   ├── config/              # 场景、LIO、cost、SCAN、导航与 RViz 配置
│   └── shell/               # 整体启动、构建与内部环境库
├── utils/                   # 核心组件与共用工具
│   ├── Filter/              # 编码前 KNN 杂波过滤与离线对照
│   ├── Traversability/      # 条件化可通行代价的数据、训练与推理
│   └── PointTransformerV3/  # 固定版本编码器源码
├── common/                  # 原 Entry 拆分后的共用组件
│   ├── cost/                # 局部/整图 cost、worker 与监测
│   ├── mapping/             # 地图、稳定上下文与体素盒
│   ├── planning/            # 目标接入、参考与跟踪
│   ├── visualization/       # ROS/RViz 与离线显示
│   ├── bag_tools/           # 采集、回放与离线数据处理
│   ├── native/              # C++ 数组、体素与过滤
│   └── pointcloud_io/       # PCD/PointCloud2 I/O
├── planner/
│   ├── light_planner/       # 原 planner，表面图/A*/优化与候选选择
│   ├── mppi_planner/        # 当前最终局部规划方案，按 SCAN 职责分类
│   │   ├── plan_manage/    # ROS 接口、目标/速度调度、常驻 worker 与资源
│   │   ├── plan_env/       # 在线分层 cost、可达场与初始盲区接入
│   │   ├── path_searching/ # 全局弧长前视与空间候选搜索
│   │   ├── mppi_opt/       # 分组采样优化、风险评分和终点/前缀语义
│   │   ├── traj_utils/     # 状态坐标变换、执行衔接与绘图
│   │   ├── scripts/        # 离线评估与接口检查
│   │   └── test/           # 行为和集成回归
│   ├── costnav_mpc/         # 独立路线学习、物理图模型与 MPC 控制
│   └── verification/        # 三个 planner 的独立导入与求解边界检查
├── Simulator/               # 仿真、机器人与场景/扫描生成
│   ├── SCAN-Planner/
│   ├── quadruped_ros2_control/
│   ├── Mid360_imu_sim/
│   ├── livox_ros_driver2/
│   ├── unitree_gazebo/
│   ├── scanning/
│   └── geneator/
├── third_party_lib/         # 独立参考工程与外部基线
│   ├── ptv3_tomography/
│   └── vst_global_planner/
├── datasets/                # 数据与教师标签
├── weights/                 # 实际 checkpoint
├── runs/                    # 训练记录与权重链接
├── outputs/                 # 独立推理、ROS 与导航输出
├── .cache/                  # 编译与仿真工作目录
└── docs/                    # 跨组件说明
```

## 代码入口

导航运行入口见 [Entrance](../Entrance/README.md)。各业务模块保留实现代码，导航运行 YAML 统一放在 `Entrance/config/`。

三个 planner 为同级独立组件，各自维护规划、模型和候选实现，运行代码不相互导入或启动。公共地图容器、编译和消息转换位于 common。当前 CostNav-MPPI 的运行方式与目录映射见 [组件说明](../planner/mppi_planner/README.md)。在线主入口是 `planner.mppi_planner.plan_manage.gazebo`，离线工具使用 `planner.mppi_planner.scripts.*`。模型、历史数据和运行结果沿用既有存放目录。

以工程根目录为工作目录，使用分类后的完整模块名。

| 工作 | 入口 |
|---|---|
| 批量生成 | `python -m utils.Traversability.data.generate` |
| 原生教师 | `python -m utils.Traversability.data.teacher` |
| 分块/近邻 | `python -m utils.Traversability.data.blocks` |
| 训练 | `python -m utils.Traversability.training.train` |
| 评估 | `python -m utils.Traversability.training.evaluate` |
| 完整点云推理 | `python -m utils.Traversability.inference.predict` |
| 绘制 GT 对比 | `python -m utils.Traversability.visualization.visualize` |
| RViz | `python -m utils.Traversability.visualization.rviz` |
| 多模型 RViz | `python -m utils.Traversability.visualization.compare_rviz` |

完整命令与环境见 [Traversability 训练流程](../utils/Traversability/docs/TRAINING_WORKFLOW.md)。

Filter 当前负责 KNN 杂波过滤。实现位于 `utils/Filter/knn.py`，由 `common/cost/local.py` 在 cost 编码前调用；参数位于 `Entrance/config/local_cost.yaml` 的 `knn_filter`。目录内保留几何过滤和离线对照，使用方式见 [Filter 说明](../utils/Filter/README.md)。


## 数据与结果

每个数据版本集中保存场景、输入 PCD、原生 Tomogram 标签与 blocks.json。按完整建筑或几何族划分 train/val/test。`datasets/cache/` 保存可复用缓存。

回归数据 `datasets/wfc_regression_20261127/` 保存大型测试建筑的条件标签和固定楼梯案例，其几何数组引用 datasets 中已有场景，不依赖 runs。

训练记录写入 `runs/{filter,cost,reconstruction}/<experiment>/`，实际checkpoint写入 `weights/<module>/<experiment>/`，runs中的best.pt和last.pt为相对符号链接。独立推理、ROS及导航写入outputs，编译和仿真工作目录使用.cache。数据和教师标签保存在datasets，详见[存放规则](STORAGE_LAYOUT.md)。Filter历史数据路径仍以实际数据包为准。
