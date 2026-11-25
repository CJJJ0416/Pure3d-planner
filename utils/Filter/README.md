# KNN 雷达杂波过滤

当前在线链路为：Faster-LIO 点云 → 稳定体素上下文 → **KNN 几何过滤** → PTv3/Utonia → FiLM 与 cost head。

本目录维护编码前的几何过滤。过滤使用 XYZ 和固定规则。

```text
Filter/
├── knn.py                 在线 KNN 统计、保守掩码、上下文缓存与查询行映射
├── knn_cuda.py            CUDA 空间索引、查询和掩码计算
├── knn_grid.cu            精确三维近邻搜索内核
├── voxel_filter.py        离线对照用的体素邻域计数过滤
├── native/voxel_filter.cpp 体素计数过滤的 C++ 实现
├── docs/                  KNN 对照与楼梯保留情况说明
└── experiments/           本地 KNN/体素过滤对照工具，沿用源码忽略规则
```

## 在线规则与配置

过滤参数继续集中在 [Entrance/config/local_cost.yaml](../../Entrance/config/local_cost.yaml) 的 `knn_filter`；真机 bag 流程使用 [real_bag.yaml](../../Entrance/config/real_bag.yaml)。

默认计算除自身以外的 16 个近邻。**只有均距超过全体均值 + 2 倍总体标准差，且第 3 近邻距离大于 0.15 m 时才删除。** 第 3 近邻距离直接取自查询结果，等价于判断半径内的其他点少于 3 个。

仿真默认 `backend: cuda`，在与 PTv3 相同的常驻推理进程中使用 CuPy。`backend: cpu` 使用 SciPy KD-tree。真机 bag 配置未设置 `backend` 时使用 CPU。CUDA 网格超过尺寸上限时走 CPU，报告记录原因。逐帧报告记录实际后端、缓存命中及查询耗时。

`LocalKNNFilter` 在完整已观测上下文上计算掩码，再同步筛选 ROI 查询与上下文索引。相同上下文复用掩码；上下文变化后重新计算。保留点随后重新编码并计算 cost。

```python
from utils.Filter.knn import KNNOptions, statistics

features, masks, report = statistics(xyz, KNNOptions(workers=4), full=False)
filtered_xyz = xyz[masks['conservative']]
```

Usage（工作区根目录，启动已有局部 cost 方案）：

```bash
source /opt/ros/humble/setup.bash
ros2 launch Entrance/launch/sim/cost.launch.py model:=tiny rviz:=true
```

在线调用由 `common/cost/local.py` 负责。`common/cost/predict.py` 组合过滤与 cost 推理；点云地图、原始上下文和删除点显示仍由各自组件管理。

## 离线检查

离线 `statistics` 使用 NumPy、SciPy 的 `cKDTree`，可输出完整半径计数。体素对照使用本目录的 C++ 源码，并通过既有原生缓存工具编译。

本地实验命令：

```bash
python -m utils.Filter.experiments.knn_filter_compare --help
python -m utils.Filter.experiments.voxel_filter_compare --help
```

对照的输入、计时边界与稀疏楼梯误删情况见 [KNN 对照说明](docs/KNN_FILTER_COMPARE.md)。`experiments/` 按工作区规则保留在本地。
