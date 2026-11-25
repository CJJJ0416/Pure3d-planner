# CostNav-MPC 独立数值基线

固定 Z MPC 由本 planner 的实际源码维护，按职责放在 `configs/`、`control/`、`geometry/`、`models/`、`data/`、`inference/` 和 `visualization/`。原兼容转发已替换为本地实现。

```text
地图与条件化风险场
  → 自身目标字段与连续 MPC
  → 预测轨迹、虚拟 odom 与机身速度
```

工作区根目录下查看独立命令：

```bash
python3 -m planner.costnav_mpc baseline --help
python3 -m planner.costnav_mpc baseline interactive --help
```

交互演示需要显式提供地图和 checkpoint，沿用 `/entry/cost_mpc/interactive/*` 话题。该数值基线与路线学习组件分别验证。在线底盘入口仍停用，本次未启用新控制方案。
