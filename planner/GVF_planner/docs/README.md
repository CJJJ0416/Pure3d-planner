# GVF 局部规划文档

这里维护 Pure3D 中 GVF 局部规划器的设计、依赖约定和逐次修改记录。

- [V1 设计与接口](v1/DESIGN.md)记录 A、C、D 数据流、MPPI 速度执行和盲区接入接口。
- [短路径 MPPI 高度引导设计](HEIGHT_GUIDANCE_DESIGN.md)记录早期将高度代价放入短路径采样的方案。
- [逐次修改记录](CHANGELOG.md)记录每次改动的范围、接口、实际行为和验证结果。
- [GVF 日常参数](../config/gvf.yaml)与 [MPPI 运行配置](../config/mppi.yaml)在启动时读取。GVF 高级参数可按 [FieldSettings](../config/field_settings.py) 中的键名加回 YAML。
- [SCAN 人工目标示意图](scan-manual-goal.html)与 [Cost 321 Tomogram 交互图](cost-321-tomogram.html)可在浏览器打开。
- [早期试验归档](../../../outputs/gvf_planner_archive_20261127/visualization)可查找移出源码目录的回放脚本和图片。

## 修改约定

1. 每次改动前，先在 `CHANGELOG.md` 新增一条记录，写明目的、涉及文件、接口和预期验证。完成后补上实际改动、运行结果和仍待验证的内容。后续调整另起一条，保留原记录。
2. 数据流、职责或接口约定有变动时，同批更新当前版本的设计文档。设计文档写当前约定，修改记录解释何时改动以及为什么改动。
3. 涉及 `common/`、Light Planner、SCAN 或 `Entrance/` 的改动，在记录里写清当前接口缺口、拟变更的拥有方、受影响入口和兼容行为。模块之间通过已定义的公开接口交互，禁止相互导入业务实现。
4. 验证结果注明条件和范围。源码检查、回放、Gazebo 闭环和实机验证各自记录实际运行结果。
