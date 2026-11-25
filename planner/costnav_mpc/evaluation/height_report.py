"""Write the evidence report for a completed fixed-checkpoint diagnosis."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--diagnosis',type=Path,required=True)
    args=parser.parse_args();out=args.diagnosis.resolve();root=args.dataset.resolve();run=args.run.resolve()
    s=json.loads((out/'summary.json').read_text());search=json.loads((out/'search_detailed.json').read_text())
    supervision=json.loads((out/'supervision_audit.json').read_text());cases=json.loads((out/'cases.json').read_text())
    strict=json.loads((out/'strict_same_xy_probes.json').read_text())
    training=json.loads((run/'training.json').read_text());manifest=json.loads((root/'manifest.json').read_text())
    from .height_diagnosis import metadata_diagnostics
    metadata_diagnostics(out,manifest,cases,json.loads((out/'groups.json').read_text()),s['stage'])
    interpretation=json.loads((out/'root_height_interpretation.json').read_text())
    assert sha(run/'best.pt')==s['checkpoint_sha256'] and sha(root/'manifest.json')==s['dataset_sha256']
    source=Path(__file__).resolve().parents[1]/'learning/layered_risk_value'
    for name,digest in training['model_source_sha256'].items():assert sha(source/name)==digest,name
    evidence=dict(training_started=False,production_changed=False,checkpoint_sha256=s['checkpoint_sha256'],
                  dataset_sha256=s['dataset_sha256'],training_json_sha256=sha(run/'training.json'),
                  test_json_sha256=sha(run/'test.json'),source_manifest_sha256=sha(manifest['source_manifest']),
                  original_epochs=training['epochs_completed'],checkpoint_epoch=s['selected_epoch'],
                  diagnostics_source_sha256={str(p.relative_to(Path(__file__).parents[1])):sha(p)
                   for p in [Path(__file__),Path(__file__).with_name('height_diagnosis.py'),Path(__file__).with_name('height_search_audit.py'),Path(__file__).parents[1]/'visualization/height_diagnosis.py']})
    (out/'audit_manifest.json').write_text(json.dumps(evidence,indent=2)+'\n')
    lines=[]
    for name,r in s['original_height_group']['regions'].items():
        lines.append(f'| {name} | {r["correct"]}/{r["groups"]} | {100*r["correct"]/r["groups"]:.2f}% |')
    group_sections=[]
    for name in s['selected_groups']:
        pair=[c for c in cases if c['group']==name]
        records=['| 样本 | local goal XYZ | 原始终点 Z | 首分支正确 | 首分支 GT regret | NN 搜索 |', '|---|---|---:|---|---:|---|']
        for c in pair:
            goal=', '.join(f'{v:.3f}' for v in c['local_goal'])
            records.append(f'| {c["id"]} | ({goal}) | {c["original_final_goal"][2]:.3f} | {c["correct"]} | {c["chosen_regret"]:.3f} | {c["nn_search"]["status"]} |')
        group_sections.append(f'''### {name}

{chr(10).join(records)}

[原始同 XY 终点与 local goal]({out/name/'goal_context.png'})。虚线为完整 GPMP 上下文，粗线为用于本轮调度的前 3 m，红叉标注上下文中的无效样本。

![GT 与网络价值、首分支和路线]({out/name/'values_routes_scores.png'})

前两列使用相同的路线关联物理层和色标。第三列分别减去各自最小 Q，以剥离公共偏置，绿色背景表示 GT 可接受首分支。第四列沿 GT 路线比较 V，并用右轴显示实际支撑高度。
''')
    b=s['branch_analysis'];a=s['label_audit'];probe=s['feature_mask_group_accuracy'];sen=s['score_sensitivity_xyz_per_m'];root_pairs=supervision['train/height_pair']
    sg=strict['groups'][0];p0,p1=sg['probes']
    text=f'''# 高度目标组成组选对率 54.8% 的离线诊断

日期：2026-11-25。固定第 27 轮 checkpoint，不训练、不选择新 checkpoint、不修改在线配置。原测试报告与原数据保留。

## 结论

主要问题是**当前监督任务与“只改变目标 Z”的检验并不一致，加上首分支价值误差较大**。GT 数值标签在当前物理图上计算正确。Z 通道存在，但固定权重的特征探针显示当前决策更依赖目标 XY。搜索另有重复扩展问题，它影响实际出路和预算，不是 54.8% 指标的计算来源。

![诊断概览]({out/'diagnosis_overview.png'})

## 1. 54.8% 实际测量什么

`evaluate.py` 先在起点邻居中取 `argmin(w + V_network)`，再检查它是否落在 `GT Q ≤ GT min Q + 0.05` 的集合。每组两个目标都正确才算组正确。仅纳入两个目标均可达、目标高度不同且 GT 最优首分支集合不重合的组。

160 个原始目标组中纳入 135 组，74 组选对。其余 25 组的 GT 最优首分支存在交集。该指标发生在搜索结果之外，测量的是成对 local goal 的首分支排序。

| 留出连接 | 正确组/有效组 | 成组正确率 |
|---|---:|---:|
{chr(10).join(lines)}

**160/160 个原始最终目标同 XY，但 0/160 个网络输入的 3 m local goal 同 XY。** local goal 的 XY 间距最小 1.70 m，中位数 5.32 m。训练集 360 个目标组、验证集 80 个目标组也全部没有严格同 XY 的 local goal 对。沿不同 GPMP 路线各取 3 m，改变了原始高度对照的条件。

纳入指标的 270 个单目标样本中，{interpretation['all']['flat_root_neighbors']} 个样本的全部起点邻居高度跨度小于 0.025 m。66 个首分支错误中有 {interpretation['all']['wrong_flat_root_neighbors']} 个发生在这种起步平面上。因此，“组错误”不能直接解释为“已经选错楼层”或“第一步 Z 方向相反”。

另一个数据范围限制是：160 份局部地图都有同 XY 的不同低 cost 物理表面，但在当前 6.4×6.4×5 m 窗口内，没有一份地图能从当前起点同时到达一对高度差至少 0.5 m 的同 XY 表面。故本次不能从已有窗口构造真正双可达的纯 Z 对照，不能通过补边制造样本。

## 2. 标签没有发现数值错算

对这 320 个目标重新执行反向 Dijkstra，并检查原始 GT Q、目标身份和 Bellman 关系。

| 检查 | 结果 |
|---|---:|
| 成对输入地图、起点、边和 token 完全相同 | 160/160 |
| 存储 V 与独立反向 Dijkstra 最大误差 | {a['stored_remaining_max_error']:.3g} |
| Bellman 等式最大误差 | {a['bellman_max_error']:.3g} |
| 存储首分支 Q 最大误差 | {a['stored_root_q_max_error']:.1f} |
| 边权与三维长度 × 归一化 cost 公式最大误差 | {a['edge_weight_formula_max_error']:.1f} |
| 有限值掩码不一致、目标坐标绑定错误、目标超过 cost 门限 | 0 / 0 / 0 |

因此，已证实的问题是任务构造和指标含义，不是这批图上的 Dijkstra 数值标签反向或高度丢失。

## 3. Z 在输入中存在，但当前模型利用偏弱

源码中 Z 进入节点相对 XYZ、边的 ΔXYZ 和长度、查询相对 XYZ、目标编码与目标减查询的 ΔXYZ。Z 按 2.5 m 归一化，XY 按 3.2 m 归一化，没有清零 Z 的代码。`goal_ref` 目前用于检查物理身份，目标节点编码 `h(goal)` 没有直接拼入价值头。

固定 checkpoint 的诊断探针如下。保持原图和标签不变，仅遮蔽网络相应特征。

| 特征探针 | 原 135 组的首分支成组正确率 |
|---|---:|
| 原模型 | 54.81% |
| 只遮蔽目标 Z 特征 | {100*probe['goal_z_zero']:.2f}% |
| 遮蔽地图、查询和目标的全部 Z 特征 | {100*probe['all_z_zero']:.2f}% |
| 只遮蔽目标 XY 特征 | {100*probe['goal_xy_zero']:.2f}% |

对目标各轴做 ±0.1 m 有限差分，去除所有邻居共同变化的偏置后，评分局部敏感性范数中位数为 X={sen[0]:.3f}、Y={sen[1]:.3f}、Z={sen[2]:.3f}。这是同一权重的依赖性探针，不是重新训练后的架构消融，扰动目标也不作为新的合法监督点。

训练中没有把同组两个目标放进专门的跨目标对比损失。组元数据主要用于采样和统计。高度组训练窗口的首节点排序配对占全部排序配对的 {100*root_pairs['root_pair_fraction']:.2f}%。当前总体配对准确率较高，不能保证起点最关键的 `argmin` 稳定。

这 320 个高度目标的全部配对正确率为 {100*b['all_pair_accuracy']:.2f}%，首节点配对正确率降到 {100*b['root_pair_accuracy']:.2f}%。GT 最优集合与下一个非最优首分支的间隔中位数为 {b['root_nonoptimal_margins']['p50']:.3f}，去除公共偏置后网络相对 Q 误差 RMSE 的中位数为 {b['relative_q_rmse']['p50']:.3f}。这足以排反关键分支。公共价值偏置本身不会改变排序，不能单独把偏置当作失败原因。

验证集只留出了一处直梯。测试坡道 F1_F2_ramp_4 是折返坡道，训练坡道 F0_F1_ramp_4 是直坡，朝向相差 180°，坡度分别约 0.133 和 0.217。当前输入只平移到起点，没有围绕重力轴旋转归一化或训练旋转增强。这是可核对的数据分布差异，尚未通过重新训练隔离其贡献。

## 4. 搜索存在独立问题

在相同的 320 个目标、同一物理图和 2048 次扩展预算下比较，不改变生产实现。

| 引导场 | 到达 | 扩展次数 P50 | 路线额外代价 P50 |
|---|---:|---:|---:|
| GT 精确剩余价值 | 320/320 | 28 | 约 0 |
| 网络剩余价值 | 315/320 | 113 | 0.048 |
| 三维欧氏启发式 | 320/320 | {search['euclidean_expansions']['p50']:.1f} | 约 0 |
| 零启发式 / Dijkstra | 320/320 | 458 | 约 0 |

网络场在可达边上违反 `h(i) ≤ w(i,j)+h(j)` 的比例中位数为 {100*search['consistency_violation_fraction']['p50']:.1f}%。它也不保证低估真实价值。当前搜索允许重新扩展节点，预算统计扩展事件而非不同节点数。5 个失败查询各扩展 2048 次，却只覆盖 215–216 个不同节点，重复扩展 1832–1833 次。

例如样本 5775，网络首步 Q 选错，随后搜索因反复扩展耗尽预算。替换为精确 GT 价值或欧氏启发式可以到达。由于原 54.8% 指标直接用首邻居 argmin 计算，修搜索不会直接改变该指标。搜索也会纠正部分局部评分错误：全部高度样本中有 73 个首邻居 argmin 错误，其中 32 个在完整 NN 搜索后首边回到了 GT 可接受集合。

## 5. 四组失败样本

两组留出坡道、两组留出直梯。每组保留相同起点和原始最终目标同 XY 的关系，同时明确展示实际网络 local goal 的差别。

{chr(10).join(group_sections)}

## 6. 严格同 XY 的真实节点探针

额外选取同一份局部地图里的真实物理节点。它不纳入原 135 组指标，也不伪装成双可达目标组。

例 {sg['group']}：目标 XY 都为 ({p0['goal_xyz'][0]:.2f}, {p0['goal_xyz'][1]:.2f})，Z 分别为 {p0['goal_xyz'][2]:.2f} 和 {p1['goal_xyz'][2]:.2f} m。低层在当前窗口中断连，网络仍给出 {100*p0['predicted_reachable']:.2f}% 可达概率和有限 V={p0['predicted_value']:.2f}。物理图正确拒绝路线。高层目标可达，GT V={p1['gt_value']:.2f}，网络 V={p1['predicted_value']:.2f}。

![严格同 XY 真实表面对照]({out/sg['group']/'strict_same_xy.png'})

## 7. 后续修改优先级，仅建议，尚未实施

1. 先改数据与验收定义。保留当前指标作为“成对局部路线首分支联合准确率”。另建局部 goal 真正同 XY、不同实际 Z 的控制组，并把双可达、单层可达、双层断连分开统计。双可达窗口需要覆盖真实连接，必要时调整场景或窗口，不能把原始最终 goal 的条件直接套到 3 m local goal。
2. 再处理网络。把成组目标和根决策纳入明确的对比与排序监督。先验证目标物理节点特征、当前连通区域的地图 token，以及跨合法边的价值一致性约束。当前 128 个 FPS token 落在相关可达区域的比例中位数只有 {100*search['fps_active_fraction']['p50']:.1f}%，应单独检查其是否影响连接关系表达。
3. 独立处理搜索。用精确图结果或可采纳启发式作为基准，学习价值用于有限分支排序或次级引导。记录唯一节点数与重复扩展，保证回退不被重复事件耗尽。该改造的路线收益与模型指标分别验证。

以上属于后续候选改进，不代表已证明哪项单独足以解决问题。本轮没有继续训练，也没有修改采样、评分权重或在线入口。

## 产物与复现

本报告依赖 `summary.json`、`cases.json`、`groups.json`、`search_detailed.json`、`supervision_audit.json`、`goal_pair_distribution.json`、`root_height_interpretation.json` 和 `strict_same_xy_probes.json`。`audit_manifest.json` 绑定模型、数据、原训练／测试报告和诊断源码校验值。

```bash
cd /home/cjh/Pure3D_ws
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=/home/cjh/Pure3D_ws
LRV_PY=/home/cjh/miniconda3/envs/pure3d-ptv3/bin/python
# 使用新的输出目录，避免覆盖本次证据
"$LRV_PY" -m planner.costnav_mpc.evaluation.height_diagnosis \\
  --dataset {root} --run {run} --output <新诊断目录> --audit-supervision
"$LRV_PY" -m planner.costnav_mpc.evaluation.height_search_audit \\
  --dataset {root} --run {run} --diagnosis <新诊断目录>
"$LRV_PY" -m planner.costnav_mpc.visualization.height_diagnosis \\
  --dataset {root} --diagnosis <新诊断目录>
"$LRV_PY" -m planner.costnav_mpc.evaluation.height_report \\
  --dataset {root} --run {run} --diagnosis <新诊断目录>
```
'''
    (out/'REPORT.md').write_text(text)
    print(str(out/'REPORT.md'))


if __name__=='__main__':main()
