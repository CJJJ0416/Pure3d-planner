# 分层风险场＋局部目标价值组件

**已停用的实验。** 当前回到 [CostNav-MPPI](../../README.md) 的固定风险网络与八组采样实现。本目录保留设计和源码，不继续训练或接入在线控制。以下为历史记录。

用途：在独立 GT 数据上训练供「采样 → 预测 → 打分 → 选择」查询的三维风险与目标价值。配置入口是本目录 `config.py`。该目录没有 ROS 发布者，也不修改在线 MPPI 入口。

当前交付阶段是 **300 窗口数据审核**。训练代码已经提供，尚未执行训练，也没有新 checkpoint。数据审核通过后才扩充 6,000 窗口并开始课程训练。

## 数据流和网络

```mermaid
flowchart TD
    A[terrain-gentle 完整 GT Tomogram] --> B[先分实体楼梯及空间区域]
    B --> C[原生 VST A* 与 GPMP]
    C --> D[保留三维弧长及实际物理层]
    D --> E[裁剪 6.4×6.4×5 m 局部 Tomogram]
    E --> F[合并重复 slice 别名 保留不同高度表面]
    F --> G[原生邻接导出及物理层约束]
    G --> H[节点 MLP 与两层图消息传递 64维]
    H --> I[128个三维 FPS token 两层四头注意力]
    I --> J[风险分支 不读取 goal]
    I --> K[价值分支 读取三维 goal]
    J --> L[cost 有符号风险距离 三维远离风险方向]
    K --> M[log1p剩余价值 可达概率]
```

这里是**完整 GT 已经完成 Tomogram，再裁剪局部窗口**。不是先对每个小块重新生成 Tomogram。没有将不同楼层压成单张 XY 图。

机身高度统一为 `ground_z + 0.32 m`，只加一次。GPMP 原始 XYZ 与弧长保留，调度点匹配到实际物理层。窗口分别保存连续 GPMP goal 和匹配后的物理 goal，便于核对差异。GPMP 不进入路径拟合、速度拟合或轨迹模仿损失。

同 XY 最终目标组使用两个真实楼层的原生查询，GPMP 分别产生当前的三维 local goal。两个 local goal 不必具有相同 XY，因为上下楼应先走向不同的连接方向。

## 输入和输出契约

| 项目 | 内容 |
|---|---|
| 地图输入 | `node_xyz[N,3]`、归一化 `node_cost[N]`、`edge_index[2,E]`、`edge_valid[E]` |
| 地图原点 | 编码时固定的机身 XYZ `anchor[3]`，相对 XYZ 按窗口半尺寸归一化 |
| 查询 | `query_xyz[Q,3]` 与 `SupportRef(nodes[Q,2], fraction[Q])` |
| 层引用 | 节点查询两个 ID 相同。边查询只能引用真实物理邻接，XYZ 必须与边插值相符 |
| 风险输出 | `cost[Q]`、`distance[Q]`、单位 `direction[Q,3]` |
| 价值输入 | 风险查询输入加 `goal_xyz[3]` |
| 价值输出 | `log_value[Q]`、`reachable[Q]`、`reachable_logit[Q]` |
| 编码缓存 | `MapSession` 按地图版本、固定 anchor、设备复用。改变 goal 不重编码 |

调用方需要在地图内容改变时增加版本。新 checkpoint 独立使用 `layered_risk_value_v1` 类型，不能替换旧二维模型直接加载。模型输出没有速度通道，后续轨迹评分器使用 `expm1(log_value)` 作终端价值，控制器仍负责连续速度。

## 标签与图边

- GT 门限是原生 `cost ≤ 15`，输入和点标签归一化为 `cost/50`。在线 `trav_cost < 0.8` 只记录为另一套语义，本数据不使用在线输入。
- 同 XY、相差不超过 `0.025 m` 的 slice 别名合并。不同高度保留独立节点。
- 先导出原生 VST 邻接，再移除超出 `0.30 m` 阶高、缺测对角角点、同柱上下及平行薄板两侧的跳边。不新增跨空洞连接。
- 有限高 cost 表面保留在几何风险图中。低 cost 通行图独立导出，避免删掉高 cost 后丢失风险监督。
- 有符号距离从低／高 cost 相邻边的中点出发，在相应物理表面拓扑内传播，低 cost 一侧为正，高 cost 一侧为负，截断至 `±1 m`。没有额外机身半径偏移。
- 方向通过实际邻接边的 XYZ 和距离变化求局部最小二乘梯度。饱和、无邻接或不唯一的方向不参与方向损失。
- 价值在**当前输入窗口的低 cost 有向图**上从 goal 反向 Dijkstra。边权是三维边长 `× (1 + 4 × 两端归一化 cost 均值)`。
- 查询点或 goal 断连时保留 `inf`，可达性标签为 0，价值回归屏蔽。未将无穷值改为任意有限值。
- 查询只取真实物理节点或真实边内插值，约 25% 查询使用边插值。查询不悬空修改 Z。
- 风险按精确物理图缓存，价值按图与 goal 缓存，接近代价按图与起点缓存。代码、图、cost、遮挡或层改变会改变缓存键。

原生 GPMP 平滑曲线可能轻微越过 `cost≤15`。路线缓存保留逐点 `valid_samples`。**窗口从当前状态到最长课程 goal 之间只要触及不合格样本，就排除整个窗口**。没有提高门限，也不把 GPMP 当作低 cost 真值。

## 数据文件

| 文件 | 内容 |
|---|---|
| `routes.json`、`routes/*.npz` | 原生 A* 节点、GPMP XYZ、弧长、物理层、有效标记、同 XY 目标组 |
| `owner.npy`、`entity.npy` | 实体楼梯及空间所有权，旋梯区域排除 |
| `windows/*.npz` | 原始 cost/ground slice、别名映射、物理节点、两类图、起点、3 个 goal、256 个查询及标签 |
| `manifest.json` | 数据、地图、场景和生成器校验值，划分、拒绝原因、统计和训练状态 |
| `validation.json` | 标签、边、独立 Dijkstra、跨集合物理节点及 manifest 校验结果 |
| `label_cache/` | 精确图版本对应的风险及价值缓存 |

8 处非旋梯按 `5/1/2` 分配，测试保留直梯和坡道，验证保留另一直梯。裁剪时掩去其他集合的所有物理表面，完整路线、同目标组和缺测版本沿用相同划分。300 窗口按五类均衡覆盖，训练／验证／测试为 180／40／80，这不等同于实体连接的数量比例。

## Usage：先生成和审核数据

从工作区根目录执行。Torch 与原生 GPMP 使用不同 Python，`prepare` 自动用系统 Python 调原生 GPMP worker。

```bash
cd /home/cjh/Pure3D_ws
export PYTHONPATH=/home/cjh/Pure3D_ws
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/layered_risk_value_mpl
LRV_PY=/home/cjh/miniconda3/envs/pure3d-ptv3/bin/python
LRV_DATA=/home/cjh/Pure3D_ws/datasets/planner/layered_risk_value_pilot_20261124
LRV_VIEW=/home/cjh/Pure3D_ws/outputs/planner/layered_risk_value_pilot_20261124

$LRV_PY -m planner.mppi_planner.learning.layered_risk_value prepare --output "$LRV_DATA"
$LRV_PY -m planner.mppi_planner.learning.layered_risk_value validate --dataset "$LRV_DATA"
$LRV_PY -m planner.mppi_planner.learning.layered_risk_value review --dataset "$LRV_DATA" --output "$LRV_VIEW"
$LRV_PY -m planner.mppi_planner.learning.layered_risk_value smoke --dataset "$LRV_DATA" --output "$LRV_VIEW/model_interface.json"
```

已完成的数据目录不能直接重复 `prepare`，查看时运行 `validate/review`。修改生成器后可用 `--rebuild-windows` 仅重建窗口并复用该目录的原生路线缓存。风险／价值缓存具有实现校验值，不混用旧标签。

`smoke` 使用随机权重检查真实三维查询、接口和缓存。没有优化器步骤，不写 checkpoint，耗时只代表单次接口检查。

## 审核通过后的扩充与课程训练

扩充命令必须提供已经审核的 300 窗口 manifest 路径与校验值，验证报告也必须对应同一个 manifest。使用**新数据目录**。

```bash
$LRV_PY -m planner.mppi_planner.learning.layered_risk_value prepare \
  --output /home/cjh/Pure3D_ws/datasets/planner/layered_risk_value_full \
  --windows 6000 --reviewed-pilot "$LRV_DATA/manifest.json" \
  --reviewed-manifest-sha256 <已审核的pilot校验值>

$LRV_PY -m planner.mppi_planner.learning.layered_risk_value validate \
  --dataset /home/cjh/Pure3D_ws/datasets/planner/layered_risk_value_full

$LRV_PY -m planner.mppi_planner.learning.layered_risk_value train \
  --dataset /home/cjh/Pure3D_ws/datasets/planner/layered_risk_value_full \
  --output /home/cjh/Pure3D_ws/runs/planner/layered_risk_value_full \
  --reviewed-manifest-sha256 <本次完整数据的校验值> --epochs 30 --device cuda
```

扩充会按规模增加原生查询预算。若严格审核后样本不足，数据标记不完整并停止，不通过重复窗口或修改门限凑数。6000 窗口和完整训练尚未实际运行。

损失为 `cost + distance + 0.2 direction + 0.5 value + 0.2 reachable + 0.5 ranking`。其中回归是 Smooth L1，方向是带掩码余弦，价值监督 `log1p(V)`，可达性是 BCE。排序比较 GT 接近代价加候选剩余价值，不使用 GPMP 相似度。

AdamW 的学习率为 `1e-3`，权衰减 `1e-4`，梯度裁剪 5，通过梯度累积实现有效 batch 16 窗口。课程为 `0.75 → 1.5 → 3 m`，每阶段至少 6 轮，每 3 轮在固定验证窗口绘图。只有排序正确率达到 85%、高度目标组成组正确率达到 90%、非法边为零才进阶。总上限 30 轮，日志单独标记课程是否全部通过。

每阶段按验证损失选择模型，测试集仅在训练结束后评估一次。当前训练可视化的速度是由所选图路径生成的明确标注的数值参考，既不是学习速度，也不是 Gazebo 或在线 MPPI 执行结果。下游采样器和实际速度验证应在 GT 网络验收后单独接入。

## 验证界限

本轮可以核对标签、物理层、断连、网络接口和梯度，不证明新模型已经学会绕障或上下楼。cost 786 不参与任何训练或 checkpoint 选择，原有在线接口和旧 checkpoint 保持独立。
