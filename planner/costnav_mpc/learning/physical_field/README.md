# CostNav-MPC 物理图与基础模型

本目录由 CostNav-MPC 自行维护分层地图裁取、物理连边、风险与价值编码、标签和数据准备。算法源码和配置均位于本 planner 内，运行时不导入其它 planner。外部 VST 的原生接口和 Tomogram 数据容器使用 `common/` 基础工具。

```bash
python3 -m planner.costnav_mpc.learning.physical_field --help
```

路线蒸馏位于相邻的 `light_route_distill/`，其运行状态与 checkpoint 沿用原数据目录。本次独立性整理未启动训练。
