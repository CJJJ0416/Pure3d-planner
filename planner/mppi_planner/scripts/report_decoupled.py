"""Report exact C++ command timestamps, planner responses and handovers.

Usage: python3 -m planner.mppi_planner.scripts.report_decoupled --input <captured mppi directory> --output <report directory>
"""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
from .plot_timings import configure
import matplotlib.pyplot as plt


def read(path):
    result=[]
    if path.exists():
        for s in path.read_text().splitlines():
            try:result.append(json.loads(s))
            except ValueError:pass
    return result


def stats(values):
    a=np.asarray(values,float);a=a[np.isfinite(a)]
    if not len(a):return dict(samples=0)
    return dict(samples=len(a),mean=float(a.mean()),p50=float(np.median(a)),p95=float(np.percentile(a,95)),maximum=float(a.max()))


def report(source,out):
    out.mkdir(parents=True,exist_ok=True)
    rows=read(source/'command_history.jsonl');active=[r for r in rows if r['command_gate']=='publish_result']
    if not active:
        status=dict(input=str(source.resolve()),command_samples=len(rows),active_samples=0,
                    state='waiting_for_active_execution',gate_counts=dict(Counter(r['command_gate'] for r in rows)))
        (out/'summary.json').write_text(json.dumps(status,indent=2))
        (out/'report.md').write_text('# 在线执行尚未开始\n\n当前记录没有正常执行样本。请在目标和全局路径就绪后恢复执行，再统计运动与换轨。\n')
        print(json.dumps(status,indent=2))
        return
    plans=[r for r in read(source/'plan_latency.jsonl') if r['status'] in ('optimized','goal_braking','braking_fallback')]
    cost=[r for r in read(source/'control_latency.jsonl') if r['status'] in ('optimized','goal_braking','braking_fallback')]
    executed_ids={r['plan_id'] for r in plans}
    responses=[r for r in read(source/'planner_responses.jsonl')
               if r['accepted'] and r['status']=='optimized' and r['plan_id'] in executed_ids]
    fsm=read(source/'fsm_timing.jsonl');visual=read(source/'visualization_timing.jsonl')
    switches=[];derivatives=[];previous=None
    for a,b in zip(rows,rows[1:]):
        dt=b['sim_time']-a['sim_time']
        if not(a['command_gate']==b['command_gate']=='publish_result' and a['version']==b['version'] and .002<=dt<=.1):previous=None;continue
        dv=np.asarray(b['velocity_world'])-a['velocity_world'];ab=dv/dt
        jerk=np.linalg.norm(ab-previous[0])/((dt+previous[1])/2) if previous is not None else np.nan
        da=np.linalg.norm(np.asarray(b['acceleration_world'])-a['acceleration_world'])/dt
        derivatives.append(dict(acceleration=float(np.linalg.norm(ab)),finite_difference_jerk=float(jerk),controller_jerk=float(da)))
        if a['plan_id']!=b['plan_id']:
            switches.append(dict(sim_time=b['sim_time'],delta_v_world=float(np.linalg.norm(dv)),
                delta_v_body=float(np.linalg.norm(np.asarray(b['command'][:2])-a['command'][:2])),
                finite_difference_jerk=float(jerk),controller_jerk=float(da)))
        previous=(ab,dt)
    key_stages=['submitted_to_command_ms','worker_roundtrip_ms','mppi_solve_ms','worker_done_to_tick_ms','planner_pack_publish_ms','transport_to_executor_ms','executor_wait_and_command_ms']
    s=dict(input=str(source.resolve()),scope='Gazebo physical run, actual 20Hz C++ command publications, not offline replay',
        command_samples=len(rows),active_samples=len(active),plan_samples=len(plans),new_cost_samples=len(cost),
        command_interval_ms=stats([r['command_interval_ms'] for r in active]),executor_compute_ms=stats([r['executor_compute_ms'] for r in active]),
        fsm_ms=stats([r['fsm_wall_ms'] for r in fsm]),visualization_ms=stats([r['total_ms'] for r in visual]),
        normal_solve_ms=stats([r['solve_ms'] for r in responses]),
        all_plan={k:stats([r[k] for r in plans]) for k in key_stages},
        new_cost={k:stats([r[k] for r in cost]) for k in key_stages+['cost_to_cmd_ms']},
        switch_delta_v_world=stats([r['delta_v_world'] for r in switches]),switch_delta_v_body=stats([r['delta_v_body'] for r in switches]),
        switch_jerk_from_velocity=stats([r['finite_difference_jerk'] for r in switches]),
        published_world_acceleration=stats([r['acceleration'] for r in derivatives]),
        controller_jerk=stats([r['controller_jerk'] for r in derivatives]),
        peak_command_speed=max(np.linalg.norm(r['command'][:2]) for r in active),
        gate_counts=dict(Counter(r['command_gate'] for r in rows)),goal_versions=sorted({r['version'] for r in active}),
        body_z_range=[min(r['odom']['position'][2] for r in active),max(r['odom']['position'][2] for r in active)],
        limitations=['Before/after runs use different manually selected goals, not controlled same-route timing.','Finite differences of velocity use simulator time and are affected by /clock quantization and speed saturation.','Gate-forced stops are reported separately from normal same-goal trajectory handovers.'])
    (out/'summary.json').write_text(json.dumps(s,indent=2))
    # Preserve every handover for source-level diagnosis.
    (out/'handovers.json').write_text(json.dumps(switches,indent=2,allow_nan=True))
    configure();fig,axes=plt.subplots(3,1,figsize=(14,11),layout='constrained')
    t=np.array([r['sim_time'] for r in rows]);origin=t[0]
    for k,label,color in [(0,'指令 vx','#277da8'),(1,'指令 vy','#df8d35')]:
        axes[0].plot(t-origin,[r['command'][k] for r in rows],label=label,color=color,linewidth=1.2)
        axes[0].plot(t-origin,[r['measured_body_velocity'][k] for r in rows],label='实测 '+label[-2:],color=color,alpha=.28,linewidth=.8)
    axes[0].set(ylabel='机身速度（m/s）',title='实际 Gazebo 运行：指令与实测 vx / vy');axes[0].legend(ncol=4,frameon=False)
    if switches:
        axes[1].scatter([r['sim_time']-origin for r in switches],[r['delta_v_world'] for r in switches],s=8,color='#278b7d',alpha=.7,label='换轨瞬间 Δv（世界 XY）')
        axes[1].axhline(s['switch_delta_v_world']['p95'],color='#d39133',linestyle='--',label=f'P95 = {s["switch_delta_v_world"]["p95"]:.3f} m/s')
    axes[1].set(ylabel='换轨相邻指令 Δv（m/s）',xlabel='仿真经过时间（s）',title='同一目标且正常执行时的滚动换轨，门控停车另计');axes[1].legend(frameon=False)
    for series,label,color in [(plans,'所有已执行规划响应','#277da8'),(cost,'新 cost → 速度响应','#278b7d')]:
        key='submitted_to_command_ms' if series is plans else 'cost_to_cmd_ms';a=np.sort([r[key] for r in series]);p=np.arange(1,len(a)+1)/len(a)
        axes[2].plot(a,p,label=label,color=color,linewidth=2)
    axes[2].set(xlabel='主机墙钟耗时（ms）',ylabel='累计比例',xlim=(0,600),ylim=(0,1.03),title='在线响应主分布：0–600 ms 放大，完整尾部保留在 JSON');axes[2].legend(frameon=False)
    for ax in axes:ax.grid(alpha=.18);ax.set_axisbelow(True)
    fig.suptitle('CostNav-MPPI：独立 C++ 执行与 visualization.cpp 在线验证',fontsize=17)
    for ext in ['png','svg']:fig.savefig(out/f'online_validation.{ext}',dpi=170,bbox_inches='tight')
    plt.close(fig)
    lines=['# 解耦后的在线运行记录','','同一地图，人工目标与旧记录不同。以下为实际在线统计，不等同于同路线受控加速实验。',
           '',f'命令样本 {len(rows)}，正常执行样本 {len(active)}，执行过的规划 {len(plans)}，新 cost 有效响应 {len(cost)}。',
           '', '| 在线指标 | 均值 | P50 | P95 |','|---|---:|---:|---:|']
    pairs=[('速度发布间隔 ms',s['command_interval_ms']),('执行器计算 ms',s['executor_compute_ms']),('FSM tick ms',s['fsm_ms']),('独立可视化 ms',s['visualization_ms']),('纯 MPPI 正常求解 ms',s['normal_solve_ms']),('任务提交 → 速度 ms',s['all_plan']['submitted_to_command_ms']),('新 cost 更新轮提交 → 速度 ms',s['new_cost']['submitted_to_command_ms']),('新 cost → 速度 ms',s['new_cost']['cost_to_cmd_ms']),('同目标换轨 Δv_world m/s',s['switch_delta_v_world']),('从速度差分得到的换轨 jerk m/s³',s['switch_jerk_from_velocity'])]
    for label,d in pairs:
        if d.get('samples'):lines.append(f'| {label} | {d["mean"]:.4f} | {d["p50"]:.4f} | {d["p95"]:.4f} |')
    lines += ['',f'最高指令速度 {s["peak_command_speed"]:.4f} m/s，实测机身 Z 范围 {s["body_z_range"]}。',
              '控制器内部加速度变化与速度差分 jerk 分别统计，不能混称。后者受 /clock 量化、采样和饱和影响。本报告不据此宣称实际 jerk 始终小于配置值。',
              '',f'门控计数：`{json.dumps(s["gate_counts"],ensure_ascii=False)}`。',
              '',f'![在线验证]({(out/"online_validation.png").resolve()})']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:s[k] for k in ['active_samples','plan_samples','new_cost_samples','command_interval_ms','executor_compute_ms','fsm_ms','visualization_ms','switch_delta_v_world']},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();report(a.input,a.output)
