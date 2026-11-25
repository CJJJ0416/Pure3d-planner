# 通用起点盲区接入

实现：[start_access.py](../start_access.py)。依赖 NumPy，不导入 ROS、Torch、图搜索或机器人模型。MPPI 已通过适配器调用该组件，A*、样条或其他 MPC 可以复用相同的解析函数与状态。

## 输入与输出

```text
当前机身 XYZ + 当前候选 XYZ/cost/连通标记 + 地图版本
                            ↓
                  resolve_start_access(...)
                            ↓
         connecting：实时 odom → 当前有效锚点（原盲区边界固定）
         waiting：无可用接入，输出具体原因
         complete：结束本轮初始例外，转回普通规划
```

所有位置需在同一个重力对齐坐标系中，单位为米。候选位置使用机身参考高度。地面节点应先加一次配置的机身高度，再与 odom 对比。仿真或真机位姿源由上游配置，此组件不依赖 Gazebo。

`connected` 由规划器提供，表示该候选能接入其正常路线图。可将已知的局部目标可达性一起并入此掩码。`attached=True` 由规划器的正常起点查询确认，不能仅凭附近存在某个低 cost 点判定。

返回的 `candidate_index` 总是指向本次调用的候选数组，不缓存上个版本的数组索引。`origin_body` 是固定盲区中心，`segment_start_body` 是本轮 odom，`anchor_body` 是有效锚点。`result.path(spacing_m=.1)` 返回从本轮 odom 到锚点的剩余三维接入线段。

## 一次接入的生命周期

1. 首次有效地图到来时保存初始位姿，后续不随机器人移动更新这个起点。
2. 按现有距离、高度、cost 与连通规则选择候选。代价为零合法，默认 cost 门限是严格 `<`。
3. 新地图到来时，先按空间位置重绑定原锚点。原锚点仍有效时保持该支路，即使其他候选代价略低，也不跳换。
4. 原锚点失效，且机器人距离初始位姿仍不超过 `attachment_tolerance_m`，允许在原半径和高度范围内重选。
5. 每次位姿更新重建 odom 到有效锚点的剩余接入段。通道宽度保持原值，豁免点仍裁剪在最初盲区半径内。已离开起点后，原锚点失效则等待同一支路恢复。
6. 正常起点查询确认已进入观测路线时标记完成。换 goal 不重启初始例外。之后遇到新的断路，交由普通规划与停车逻辑处理。
7. 地图过期时 `map_fresh=False` 返回等待，不继续使用旧连接。新定位会话才显式调用 `state.reset()`。

这是配置的近身接入例外。规划器的机身碰撞、占用或接入整段检查可通过 `connector_allowed(segment_start, anchor)` 回调接入，返回 False 的候选不会采用。通用 `connector_coordinates` 接受独立的 `bounds_origin`，将实时线段与固定盲区范围分别判断。模型输入和发布的 `trav_cost`、XYZ 均不由该组件修改。组件不设置额外的接入限速。

## 最小接入示例

```python
from common.planning.start_access import (
    StartAccessConfig, StartAccessState, resolve_start_access,
)

# 每个机器人/定位会话保存一份，不能在每次规划或换目标时重建。
state = StartAccessState()
config = StartAccessConfig(
    radius_m=1.0,
    height_tolerance_m=0.12,
    attachment_tolerance_m=0.16,
    anchor_match_m=0.10,
    cost_limit=0.8,
)

# 每次地图或位姿更新时调用。
result = resolve_start_access(
    state, body_xyz, candidate_body_xyz, candidate_cost, candidate_connected,
    config=config, map_version=cost_version,
    attached=normal_start_query_succeeded,
    map_fresh=cost_is_fresh,
)
if result.active:
    connector = result.path()
    endpoint_id = candidate_ids[result.candidate_index]
    # 图搜索从 endpoint_id 开始，再接上 connector。
    # MPC/样条把 connector 作为初始前缀，后续保留正常路线和动力学检查。
elif result.status == 'waiting':
    # 交给规划器现有的制动/停车逻辑。
    reason = result.reason
else:
    # 普通起点查询。complete 不代表后续目标已经可达。
    pass
```

此示例是适配契约。接入其他 planner 时，还需要实现候选与其内部节点 ID 的对应，以及如何将该前缀交给其搜索器或控制器。

## 当前 MPPI 适配

- 配置沿用 `Entrance/config/real/costnav.yaml` 的已有参数，没有新增一套半径或限速配置。
- `ObservedTerrain.from_body` 调用公共解析器，替换原先“锚点丢失就持续返回”的状态管理。
- `CostNavStartAccess` 将选中的物理支撑位置匹配到原生 Tomogram 中的同层连通节点。
- 正常接入是否完成，先确认原生搜索器的起点匹配和当前连边，再用 MPPI 相同的最近邻扫掠代价与双线性轨迹代价查询确认当前位置。仅命中低代价栅格但连续查询仍超限时，继续保留实时剩余接入段。
- 私有前缀继续由现有 EntryScene/EntryField/EntryGoalField 提供。发布 cost 不变。
- 只有锚点首次建立或真正重选时清理 MPPI 热启动。普通 cost 刷新和目标参考刷新不因此重置。
- `/entry/mppi/status` 的 `start_exemption` 记录 `reason`、`map_version`、`origin_body`、`anchor_body`、`revision`、`reselections`。不生效时也保留诊断。

主要等待原因：`stale_map`、`initial_access_disabled`、`outside_initial_region`、`no_valid_connected_anchor`、`anchor_lost_after_departure`。MPPI 适配失败另外报告 `no_low_cost_graph` 或 `no_compatible_native_anchor`。

## 验证

单元测试覆盖旧锚点删除、变高、数组换序、缺图恢复、离开起点后失效与恢复、完成后不重开、跨高度拒绝、距离和 cost 边界、零代价、整段检查回调与纯 NumPy 导入。MPPI 适配测试覆盖真实建图后的旧锚点失效重选。

保存快照重放及明确标注的局部 cost 扰动验证位于 [本轮结果](../../../runs/planner/shared_start_access_20261125/REPORT.md)。离线优化与实际闭环运动分别记录。
