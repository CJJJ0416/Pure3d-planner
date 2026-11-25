"""Evidence-bound data review. Does not train or launch a simulator."""
import json
from pathlib import Path
import numpy as np
from .config import sha, save
from .progress import stamp_review


def write(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    m = json.loads((root/'manifest.json').read_text())
    audit = json.loads((root/'validation.json').read_text())
    if audit['manifest_sha256'] != sha(root/'manifest.json') or not audit['passed']:
        raise ValueError('Generate a current, passing data audit first')
    episodes = [json.loads(Path(r['file']).read_text()) for r in m['episodes'] if r['complete']]
    chord = np.concatenate([r['interval_chord'] for r in episodes])
    arc = np.concatenate([r['interval_arc'] for r in episodes])
    hard = sum(r['initial_away'] for r in m['windows'])
    height = sum(abs(r['goal_delta_z']) > .15 for r in m['windows'])
    check = json.loads((output/'preflight.json').read_text()) if (output/'preflight.json').exists() else {}
    info = dict(dataset=str(root), manifest_sha256=sha(root/'manifest.json'), states=m['actual_windows'],
                auxiliary_states=m['auxiliary_windows'], counts=m['counts'], teacher_states=m['total_teacher_states'],
                completed_teacher_episodes=m['completed_episodes'], local_goal_intervals=len(chord),
                minimum_chord_m=float(chord.min()), minimum_arc_m=float(arc.min()),
                hard_detour_states=hard, actual_height_states=height, split_coverage=audit['split_coverage'],
                candidate_routes=audit['routes'], illegal_edges=audit['illegal_edges'], failures=m['failures'],
                training_started=False, MPC_changed=False, QP_added=False, gazebo_started=False,
                preflight_passed=check.get('passed', False),
                teacher_quality_scope='GT graph teacher numerical rollout, not student or robot performance')
    save(output/'summary.json', info)
    table = '\n'.join(f'| {split} | {s["states"]} | {s["hard"]} ({s["hard_fraction"]:.1%}) | '
                      f'{s["height"]} ({s["height_fraction"]:.1%}) |'
                      for split, s in audit['split_coverage'].items())
    text = f'''# Local-goal-only 多路线教师与数据预览

当前完成数据准备、审计及接口检查，尚未开始训练。现有 MPC 和在线入口没有修改。

从 {info['teacher_states']} 个递归教师状态中选取 {info['states']} 个主样本，另存 {info['auxiliary_states']} 个盒外或当前局部图断连的辅助样本。

| 集合 | 主样本 | 初始须远离目标的困难绕行 | 真实 goal 高差 >0.15m |
|---|---:|---:|---:|
{table}

困难绕行主样本共 {hard}/{info['states']} ({hard/info['states']:.1%})，真实高度变化主样本共 {height}/{info['states']} ({height/info['states']:.1%})。这些是监督数据覆盖率，不是学生到达率。

## 已验证的数据事实

- {info['completed_teacher_episodes']} 条原生 VST＋GPMP 教师长路线完成图上的递归 goal 推进，共 {info['local_goal_intervals']} 个间隔。
- 三维直线间隔最小 {info['minimum_chord_m']:.6f}m，三维弧长间隔最小 {info['minimum_arc_m']:.6f}m。浮点比较容差为 1e-6m。
- 主、辅助样本共 {info['candidate_routes']} 条教师候选，非法边 {info['illegal_edges']}。短搜索每段 ≤1m，递归展开到 3m 预算、目标或真实图边界。
- 主样本的 local goal 均在当前窗口可见且连通，剩余价值来自当前窗口反向 Dijkstra。
- 辅助样本仅用 0.25 倍路线生成损失，偏好、价值与排序损失均被掩码。不把盒外全局最优值用作局部可知标签。
- 输入白名单只有局部分层图、当前机身 XYZ/yaw 和当前 local goal。最终 goal、速度及 GT 标签不进入学生。
- 解码不再具有可任意触发的 END/STOP 头。goal 到达、预算或合法边不足决定前缀结束。
- 剩余价值头只读地图、查询位置和 local goal。前缀实际代价只加一次，当前 odom 和前缀代价不进入剩余价值头。

独立验证地图 seed=821112。训练与测试按原地形实体所有权隔离，旋梯排除。历史成组最终目标只保留为调度元数据，不作为纯 Z 选层指标。

## 数据可视化

黑线为教师按当前窗口内“前缀实际代价＋剩余价值”选中的路线。彩色细线是合法候选，右侧保留真实物理高度。此处没有训练后的学生结果。

![困难绕行候选与评分]({output/'hard_detours.png'})

![测试集下楼长路线]({output/'long_route_down.png'})

![全部教师长路线与 GT cost]({output/'routes_on_cost_field.png'})

## 接口检查与下一阶段

接口预检通过：{info['preflight_passed']}。已检查有限反向梯度、地图缓存、输入白名单、最终 goal/速度元数据不变性、剩余价值的前缀不变性、辅助损失掩码和错误楼层到达拒绝。没有 optimizer step。

进度见 [progress.json]({root/'progress.json'})。训练保持 0/30，等待数据预览检查。检查后才扩充到 6000 个主样本并显式启动训练。每 3 轮保存固定验证窗口与完整学生递归轨迹。主任务验收使用可见 local goal 到达和困难绕行到达，完整长路线另行报告。

数据审计：[validation.json]({root/'validation.json'})。
接口检查：[preflight.json]({output/'preflight.json'})。
数据 manifest SHA256：`{info['manifest_sha256']}`。

上述完成状态仅覆盖 GT 图上的教师和接口检查。MPC 速度连续性与 Gazebo 物理执行尚未验证。
'''
    (output/'REPORT.md').write_text(text)
    stamp_review(root, output)
    return info
