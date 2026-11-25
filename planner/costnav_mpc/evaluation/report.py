"""Summarize static-field training separately from executed MPC route metrics."""
import argparse
import json
from pathlib import Path

import numpy as np

from planner.costnav_mpc.configs.defaults import dump


def run(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    training=json.loads((root/'training/training.json').read_text())
    history=training['history']
    rows=[]
    for path in sorted((root/'validation').glob('epoch_*/report.json')):
        report=json.loads(path.read_text())
        if not report.get('complete'): continue
        routes=report['routes']
        latency=np.concatenate([np.load(path.parent/f'route_{i:02d}.npz')['latency_ms'] for i in range(len(routes))])
        stops=[s for r in routes for s in r['stops']]
        row=dict(epoch=report['epoch'],directory=str(path.parent.resolve()),
            routes_reached=report['reached_routes'],routes_total=len(routes),
            goals_reached=sum(r['reached'] for r in routes),goals_total=sum(r['goals'] for r in routes),
            cost_violations=sum(r['raw_cost_violations'] for r in routes),
            arrival_max_speed=max([s['absolute_speed'] for s in stops],default=None),
            max_speed=max(r['max_speed'] for r in routes),
            max_acceleration=max(r['max_acceleration'] for r in routes),
            max_jerk=max(r['max_jerk'] for r in routes),
            solve_p50_ms=float(np.median(latency)),solve_p95_ms=float(np.percentile(latency,95)),
            failures=[dict(source=r['source'],reason=r['reason']) for r in routes if r['reason']!='all_goals_stopped'])
        rows.append(row)
    best=min(history,key=lambda r:r['validation']['loss'])
    complete=training['complete'] and any(r['epoch']==training['target_epochs'] for r in rows)
    summary=dict(complete=complete,epochs_completed=training['epochs_completed'],target_epochs=training['target_epochs'],
        dataset=training['dataset'],best_field_epoch=best['epoch'],best_field_validation=best['validation'],
        fixed_z_numerical_only=True,expert_matching_loss=False,braking_risk_loss=False,
        checkpoint_selection='static field validation loss',reviews=rows)
    dump(root/'summary.json',summary)
    epochs=[r['epoch'] for r in history]
    fig,axes=plt.subplots(1,3,figsize=(15,4),layout='constrained')
    for key in ['train','validation']:
        axes[0].plot(epochs,[r[key]['loss'] for r in history],label=key)
    axes[0].axvline(12,color='gray',ls='--',label='resumed at 12')
    axes[0].set(xlabel='Epoch',ylabel='Static field loss',yscale='log');axes[0].legend()
    for key in ['distance_mae','cost_mae']:
        axes[1].plot(epochs,[r['validation'][key] for r in history],label=key)
    axes[1].set(xlabel='Epoch',ylabel='Validation MAE');axes[1].legend()
    if rows:
        axes[2].plot([r['epoch'] for r in rows],[r['goals_reached']/r['goals_total'] for r in rows],marker='o',label='goals stopped')
        axes[2].plot([r['epoch'] for r in rows],[r['routes_reached']/r['routes_total'] for r in rows],marker='s',label='full routes')
    axes[2].set(xlabel='Epoch',ylabel='Completion fraction',ylim=(0,1.05));axes[2].legend()
    fig.suptitle('Static field accuracy and full numerical rollout are separate evaluations')
    fig.savefig(root/'training_progress.png',dpi=150);plt.close(fig)
    lines=['# 30 轮续训与目标间距修正','',
        f"从第 12 轮续训。已完成 {training['epochs_completed']}/{training['target_epochs']} 轮。固定 Z，只做数值闭环，没有启动仿真。",
        '', '网络只学习静态距离、cost 和方向。GPMP 只提供 local goal。目标点按完整路线弧长重新均分，末尾不再追加很近的点。当前 4 条验证路线共 13 个目标。到达后绝对平移速度和 yaw rate 为零，停留 0.5 s 后切换。',
        '', f"按静态场验证损失选择的 best 权重为第 {best['epoch']} 轮。完整路线到达效果独立报告。",
        '', '| 轮数 | 验证 loss | 距离 MAE (m) | cost MAE | 完整路线 | 目标停稳 | 到达最大速度 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        val=next(r['validation'] for r in history if r['epoch']==row['epoch'])
        lines.append(f"| {row['epoch']} | {val['loss']:.5f} | {val['distance_mae']:.4f} | {val['cost_mae']:.4f} | {row['routes_reached']}/{row['routes_total']} | {row['goals_reached']}/{row['goals_total']} | {row['arrival_max_speed']} |")
    lines += ['', '![训练曲线](training_progress.png)', '',
        '每轮次目录 validation/epoch_XX 含 4 条整路线图和逐步数组。图片显示所选目标、执行轨迹、网络距离方向和 vx、vy。青色圆圈与竖线为零速度停稳时刻。失败原因和原始 cost 越界数记录在 report.json。',
        '', '新目标序列与旧 17 目标实验不同。表中第 12 轮已用新序列重新评估，与后续轮次使用相同目标。不同轮次的控制器与上限保持一致。耗时见 summary.json，前期基线与续训存在并行计算，不用这些耗时作独立性能对照。',
        '', '没有使用测试集选权重，没有添加 GPMP 路径或速度匹配损失。']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',type=Path,required=True)
    args=parser.parse_args();result=run(args.experiment)
    print(json.dumps(dict(complete=result['complete'],epochs=result['epochs_completed'],best=result['best_field_epoch'],reviews=len(result['reviews']))))


if __name__=='__main__': main()
