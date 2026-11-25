"""Summarize completed layered training without changing model selection."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run, root, out = args.run.resolve(), args.dataset.resolve(), args.output.resolve()
    training = json.loads((run/'training.json').read_text())
    if not training['complete']:
        raise ValueError('The final report requires completed training and held-out evaluation')
    test = json.loads((run/'test.json').read_text())
    manifest = json.loads((root/'manifest.json').read_text())
    fingerprint, checkpoint = sha(root/'manifest.json'), sha(run/'best.pt')
    if not (fingerprint == training['dataset_sha256'] == test['dataset_sha256']):
        raise ValueError('Dataset fingerprints do not agree')
    if not (checkpoint == training['selected_checkpoint_sha256'] == test['checkpoint_sha256']):
        raise ValueError('Selected checkpoint and test fingerprints do not agree')
    if training['selected_stage'] != test['checkpoint_stage']:
        raise ValueError('Checkpoint stage and evaluation stage do not agree')
    out.mkdir(parents=True, exist_ok=True)
    history = training['history']
    validation = [x for x in history if 'validation' in x]
    epochs = [x['epoch'] for x in validation]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout='constrained')
    ax = axes[0, 0]
    ax.plot([x['epoch'] for x in history], [x['train_loss'] for x in history], label='training')
    ax.plot(epochs, [x['validation']['loss'] for x in validation], 'o-', label='validation')
    ax.set(title='Joint loss', ylabel='loss')
    for key, label in [('ranking_accuracy', 'learned value'),
                       ('euclidean_prefix_ranking_accuracy', 'prefix + Euclidean'),
                       ('prefix_only_ranking_accuracy', 'prefix only'),
                       ('hard_ranking_accuracy', 'learned: hard pairs')]:
        axes[0, 1].plot(epochs, [x['validation'][key] for x in validation], 'o-', label=label)
    axes[0, 1].axhline(.85, c='#777', ls=':', label='ranking gate')
    axes[0, 1].set(title='Branch ranking and baselines', ylabel='accuracy', ylim=(0, 1.03))
    axes[0, 2].plot(epochs, [x['validation']['height_group_accuracy'] for x in validation], 'o-', label='whole height group')
    axes[0, 2].axhline(.9, c='#777', ls=':', label='height gate')
    axes[0, 2].set(title='Same-start different-height goal groups', ylabel='accuracy', ylim=(0, 1.03))
    for key, label in [('cost_mae', 'cost MAE'), ('distance_mae', 'risk distance MAE (m)')]:
        axes[1, 0].plot(epochs, [x['validation'][key] for x in validation], 'o-', label=label)
    axes[1, 0].set(title='Risk field errors', ylabel='absolute error')
    axes[1, 1].plot(epochs, [x['validation']['value_mae'] for x in validation], 'o-', label='value MAE')
    axes[1, 1].plot(epochs, [x['validation']['log_value_mae'] for x in validation], 'o-', label='log-value MAE')
    axes[1, 1].set(title='Remaining passage value errors', ylabel='absolute error')
    for key, label in [('reachable_precision', 'reachability precision'),
                       ('reachable_recall', 'reachability recall'),
                       ('guided_reach_rate', 'bounded search reaches'),
                       ('exact_fallback_rate', 'exact fallback rate')]:
        axes[1, 2].plot(epochs, [x['validation'][key] for x in validation], 'o-', label=label)
    axes[1, 2].set(title='Graph query diagnostics', ylabel='fraction', ylim=(0, 1.03))
    transitions = [x['epoch']+.5 for x in history if 'advanced_to_stage' in x]
    for ax in axes.flat:
        for at in transitions:
            ax.axvline(at, c='#9ba7ad', lw=1, ls='--')
        ax.set_xlabel('epoch')
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)
    fig.suptitle('GT validation only | dashed lines: curriculum transition | held-out test evaluated once')
    fig.savefig(out/'training_curves.png', dpi=170)
    plt.close(fig)
    counts = {split: sum(r['split'] == split for r in manifest['windows'])
              for split in ('train', 'validation', 'test')}
    summary = dict(training_complete=training['complete'], curriculum_complete=training['curriculum_complete'],
                   heldout_test_passed=training['heldout_test_passed'], integration_ready=training['integration_ready'],
                   epochs=training['epochs_completed'], selected_epoch=training['selected_epoch'],
                   selected_stage=training['selected_stage'], dataset_sha256=fingerprint,
                   checkpoint_sha256=checkpoint, split_counts=counts,
                   test={k: v for k, v in test.items() if k != 'records'})
    (out/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False)+'\n')
    by_id = {r['id']: r for r in test['records']}
    groups = {}
    for row in manifest['windows']:
        if row['split'] == 'test' and row.get('pair_group'):
            groups.setdefault(row['pair_group'], []).append(row)
    failures, eligible, group_statistics = [], 0, {}
    stage = test['checkpoint_stage']
    for name, rows in groups.items():
        if len(rows) != 2 or not all(by_id[r['id']]['positive'] for r in rows):
            continue
        if abs(rows[0]['goal_xyz'][stage][2]-rows[1]['goal_xyz'][stage][2]) <= .05:
            continue
        targets = []
        for row in rows:
            with np.load(root/row['label_file']) as label:
                gt = label['start_candidate_weight']+label['start_candidate_value'][stage]
                targets.append(set(label['start_candidates'][np.isfinite(gt) & (gt <= np.min(gt)+.05)].tolist()))
        if targets[0] & targets[1]:
            continue
        eligible += 1
        region = name.split('_pair_')[0]
        group_statistics.setdefault(region, dict(eligible=0, correct=0))['eligible'] += 1
        group_statistics[region]['correct'] += int(all(by_id[r['id']]['start_branch_correct'] for r in rows))
        if not all(by_id[r['id']]['start_branch_correct'] for r in rows):
            failures.append(dict(group=name, cases=[dict(id=r['id'],
                start_xyz=r['start_xyz'], goal_xyz=r['goal_xyz'][stage],
                first_branch_correct=by_id[r['id']]['start_branch_correct'],
                branch_regret=by_id[r['id']]['branch_regret'],
                guided_reached=by_id[r['id']]['guided_reached']) for r in rows]))
    if eligible != test['height_groups_evaluated']:
        raise ValueError('Height-group diagnostic denominator differs from test evaluation')
    (out/'height_group_failures.json').write_text(json.dumps(dict(eligible_groups=eligible,
         failed_groups=len(failures), regions=group_statistics, failures=failures), ensure_ascii=False, indent=2)+'\n')
    from planner.costnav_mpc.learning.layered_risk_value.review import render_2d
    preview = json.loads((run/'test_review/examples.json').read_text())
    compact = [next(r for r in preview['examples'] if r['kind'] == kind)
               for kind in ('detour', 'up', 'down', 'height_pair')]
    compact_out = out/'test_preview'
    compact_out.mkdir(exist_ok=True)
    (compact_out/'examples.json').write_text(json.dumps(dict(stage=preview['stage'],
         trained_predictions=True, examples=compact), indent=2)+'\n')
    render_2d(root, compact_out, compact, trained=True)
    labels = [
        ('分支排序正确率', 'ranking_accuracy', '%'),
        ('困难配对排序正确率', 'hard_ranking_accuracy', '%'),
        ('前缀＋欧氏距离排序基线', 'euclidean_prefix_ranking_accuracy', '%'),
        ('仅前缀排序基线', 'prefix_only_ranking_accuracy', '%'),
        ('高度目标组成组选对率', 'height_group_accuracy', '%'),
        ('可达性精确率', 'reachable_precision', '%'),
        ('可达性召回率', 'reachable_recall', '%'),
        ('cost MAE', 'cost_mae', ''),
        ('风险距离 MAE', 'distance_mae', ' m'),
        ('风险方向平均角误差', 'direction_error_deg', '°'),
        ('剩余价值 MAE', 'value_mae', ''),
        ('非法边', 'illegal_edges', ''),
        ('错误楼层到达', 'wrong_floor_arrivals', ''),
    ]
    table = ['| 指标 | 留出测试 |', '|---|---:|']
    for name, key, unit in labels:
        value = test[key]
        text = f'{100*value:.2f}%' if unit == '%' else f'{value:.4f}{unit}'
        table.append(f'| {name} | {text} |')
    region_table = ['| 留出连接 | 高度组成组选对 |', '|---|---:|']
    for name, values in group_statistics.items():
        region_table.append(f'| {name} | {values["correct"]}/{values["eligible"]} |')
    benchmark_text = ''
    if (out/'inference_benchmark.json').exists():
        bench = json.loads((out/'inference_benchmark.json').read_text())
        if bench['checkpoint_sha256'] != checkpoint or bench['dataset_sha256'] != fingerprint:
            raise ValueError('Benchmark fingerprints do not match the reported model')
        lines = ['| 阶段 | P50 ms | P95 ms |', '|---|---:|---:|']
        for name, key in [('文件加载', 'load_ms'), ('CPU FPS', 'fps_ms'), ('传输', 'transfer_ms'),
                          ('地图编码', 'encoding_ms'), ('首次查询', 'first_query_ms'),
                          ('缓存查询', 'cached_query_ms'), ('新地图到首次查询总计', 'fresh_map_total_ms')]:
            v = bench['timing'][key]
            lines.append(f'| {name} | {v["p50"]:.3f} | {v["p95"]:.3f} |')
        benchmark_text = '\n独立 GPU 推理测量，100 个验证窗口。查询批次为 128 风险点＋128 分支末端及可见目标边界。\n\n'+ '\n'.join(lines)
        benchmark_text += '\n\n总计按每个样本直接测量，不能由分阶段 P95 相加。包含 GT 文件加载和 FPS，不含 Tomogram 转换、建图、搜索、QP 或 ROS。\n'
    text = f'''# 分层风险与价值训练结果

完成 {training['epochs_completed']} 轮。所选模型为第 {training['selected_epoch']} 轮、课程阶段 {training['selected_stage']}。
课程通过：{training['curriculum_complete']}。留出测试通过：{training['heldout_test_passed']}。后续接入条件满足：{training['integration_ready']}。

训练／验证／测试窗口数为 {counts['train']}／{counts['validation']}／{counts['test']}。
高度成组指标实际纳入 {test['height_groups_evaluated']} 组，不把首分支相同的目标组算作高度选择证据。
失败的 {len(failures)} 组逐例记录在 [height_group_failures.json]({out/'height_group_failures.json'})。

{chr(10).join(table)}

{chr(10).join(region_table)}

有限搜索到达率 {100*test['guided_reach_rate']:.2f}%，精确回退比例 {100*test['exact_fallback_rate']:.2f}%。这两项受图搜索和回退机制影响，不能当作网络单步选路正确率。
非法边与错层到达受物理图约束，网络的高度分支表现由成组指标单独衡量。

编码 P50/P95：{test['encoding_ms']['p50']:.3f}/{test['encoding_ms']['p95']:.3f} ms。这不含加载、FPS 和数据传输。
查询与指标 P50/P95：{test['query_and_metrics_ms']['p50']:.3f}/{test['query_and_metrics_ms']['p95']:.3f} ms，含风险、分支、目标边界、全图节点价值查询以及误差计算。

{benchmark_text}

![训练曲线]({out/'training_curves.png'})

![测试集二维 cost 与路径]({compact_out/'paths_cost_2d.png'})

![测试集路径高度]({run/'test_review/height_profiles.png'})

这些结果来自 terrain-gentle GT 局部窗口。QP 跟踪、速度输出、在线预测 cost 适配和 Gazebo 闭环尚未执行。
8 处非旋梯连接中，7 处有通过原生检查的跨高度专家路线，F0_F1_switchback_2 未提供合格跨高度路线，没有补未知边。

checkpoint SHA256：`{checkpoint}`。
dataset manifest SHA256：`{fingerprint}`。
'''
    (out/'REPORT.md').write_text(text)
    print(json.dumps({k: v for k, v in summary.items() if k != 'test'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
