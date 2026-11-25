"""Detour, branch ranking and height previews from real stored GT windows."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
from scipy.spatial import cKDTree

from .config import save, sha
from .data import load_state


def style():
    font = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name()
    plt.rcParams.update({'font.family': font, 'axes.unicode_minus': False, 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})


def cost_image(ax, raw, route=None, reference_xyz=None):
    """Display one route-associated physical surface per XY, never model input."""
    xyz = raw['node_xyz']; p = xyz[route] if reference_xyz is None else np.asarray(reference_xyz)
    _, nearest = cKDTree(p[:, :2]).query(xyz[:, :2])
    dz = abs(xyz[:, 2]-p[nearest, 2]); resolution = float(raw['resolution'])
    origin = xyz[:, :2].min(0); ij = np.rint((xyz[:, :2]-origin)/resolution).astype(int)
    shape = ij.max(0)+1; key = ij[:, 0]*shape[1]+ij[:, 1]
    order = np.lexsort((raw['node_cost'], dz, key)); _, first = np.unique(key[order], return_index=True)
    take = order[first]; take = take[dz[take] < .31]
    field = np.full(shape, np.nan); field[ij[take, 0], ij[take, 1]] = raw['node_cost'][take]
    cmap = plt.get_cmap('RdYlGn_r').copy(); cmap.set_bad('#e2e7eb')
    extent = [origin[0]-resolution/2, origin[0]+(shape[0]-.5)*resolution,
              origin[1]-resolution/2, origin[1]+(shape[1]-.5)*resolution]
    image = ax.imshow(field.T, origin='lower', extent=extent, cmap=cmap, vmin=0, vmax=1, interpolation='nearest')
    ax.set_xlim(extent[:2]); ax.set_ylim(extent[2:]); ax.set_aspect('equal')
    return image


def long_background(ax, manifest, row, reference):
    role = 'validation' if row['map_role'] == 'independent_validation' else 'base'
    folder = Path(manifest['gt_cache'])/role
    with np.load(folder/'nodes.npz') as data:
        xyz, cost = data['xyz'], data['cost']
    low = reference[:, :2].min(0)-1.1; high = reference[:, :2].max(0)+1.1
    keep = ((xyz[:, :2] >= low) & (xyz[:, :2] <= high)).all(1)
    raw = dict(node_xyz=xyz[keep], node_cost=cost[keep], resolution=np.float32(.1))
    return cost_image(ax, raw, reference_xyz=reference)


def plot_row(axes, raw, row, student=None):
    xyz = raw['node_xyz']; lengths = raw['route_length']; winner = int(raw['selected'])
    paths = [r[:n] for r, n in zip(raw['route_nodes'], lengths)]
    colors = plt.get_cmap('tab10')(np.arange(8)); ax = axes[0]
    cost_image(ax, raw, paths[winner])
    for i, chain in enumerate(paths):
        if not len(chain):
            continue
        p = xyz[chain]; ax.plot(*p[:, :2].T, c=colors[i], lw=1.2, alpha=.75)
        marks = raw['route_segment_ends'][i]; marks = marks[marks >= 0]
        ax.scatter(*p[marks, :2].T, c=[colors[i]], s=18, edgecolor='white', linewidth=.4)
        ax.annotate(str(i), p[-1, :2], fontsize=8, color=colors[i])
    p = xyz[paths[winner]]
    ax.plot(*p[:, :2].T, c='#101d29', lw=3, label=f'GT 排序选中 #{winner}')
    if student is not None and len(student.path_xyz) > 1:
        ax.plot(*student.path_xyz[:, :2].T, c='#006ed0', lw=2.5, ls='--', label='学生生成')
    start, goal = raw['start_xyz'], raw['goal_xyz']
    ax.scatter(*start[:2], c='black', s=36, marker='s', zorder=6)
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    visible = xlim[0] <= goal[0] <= xlim[1] and ylim[0] <= goal[1] <= ylim[1]
    if visible:
        ax.scatter(*goal[:2], c='#b23284', marker='*', s=120, zorder=6)
    else:
        direction = goal[:2]-start[:2]; direction /= max(np.linalg.norm(direction), 1e-8)
        ax.annotate('local goal 在窗口外', xy=start[:2]+direction*.9, xytext=start[:2],
                    arrowprops=dict(arrowstyle='->', color='#a63a82'), color='#a63a82', fontsize=8)
    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set(title=f'#{row["id"]} {row["split"]}/{row["kind"]} | 多段短 Dijkstra\nlocal goal XYZ=({goal[0]:.2f}, {goal[1]:.2f}, {goal[2]:.2f})',
           xlabel='世界 X (m)', ylabel='世界 Y (m)')
    ax.legend(fontsize=8, loc='best')
    ax = axes[1]; valid = raw['route_valid']; ids = np.flatnonzero(valid)
    q = raw['route_q'][valid]; regret = q-q.min()
    bars = ax.bar(ids, regret, color=colors[ids], alpha=.8)
    for bar, i in zip(bars, ids):
        if i == winner:
            bar.set_edgecolor('black'); bar.set_linewidth(2.)
        ax.text(i, float(raw['route_q'][i]-q.min())+.02, f'{raw["route_q"][i]:.2f}', ha='center', fontsize=8)
    ax.set(title=f'整段排序：前缀实际 cost＋当前窗口内 GT 剩余代价\n柱高为 Q−最小 Q，柱顶为实际 Q',
           xlabel=f'候选编号（Light 规则优先 #{row["light_first"]}）', ylabel='相对通行代价', xticks=ids)
    ax.grid(axis='y', alpha=.2)
    ax = axes[2]
    for i, chain in enumerate(paths):
        if not len(chain):
            continue
        p = xyz[chain]; arc = np.r_[0., np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
        ax.plot(arc, p[:, 2], c=colors[i], lw=2.5 if i == winner else 1., alpha=.9 if i == winner else .6)
        ends = raw['route_segment_ends'][i]; ends = ends[ends >= 0]
        ax.scatter(arc[ends], p[ends, 2], c=[colors[i]], s=13)
    ax.axhline(goal[2], c='#a63a82', ls=':', label=f'local goal Z={goal[2]:.2f}')
    ax.set(title='真实物理层上的高度变化（圆点为短段接缝）', xlabel='三维弧长 (m)', ylabel='机身参考 Z (m)')
    ax.legend(fontsize=8); ax.grid(alpha=.2)


def select_examples(rows):
    selected = []
    preferred = 'test' if any(r['split'] == 'test' for r in rows) else 'validation'
    for kind in ('detour', 'up', 'down'):
        pool = [r for r in rows if r['kind'] == kind and r['split'] == preferred]
        if pool:
            selected.append(max(pool, key=lambda r: r.get('original_light_choice_regret') or 0.))
    val = [r for r in rows if r['split'] == 'validation' and r['kind'] in ('up', 'down')]
    if val:
        selected.append(max(val, key=lambda r: abs(r['selected_delta_z'])))
    groups = {}
    for r in rows:
        if r.get('pair_group') and r['split'] == preferred:
            groups.setdefault(r['pair_group'], []).append(r)
    pair = next((p for p in groups.values() if len(p) == 2), [])
    selected.extend(pair)
    away = [r for r in rows if r['initial_away']]
    if away:
        selected.append(max(away, key=lambda r: r['selected_initial_distance_increase']))
    return list({r['id']: r for r in selected}.values())


def render(root, output, rows=None, student=None):
    root, output = Path(root), Path(output); output.mkdir(parents=True, exist_ok=True); style()
    manifest = json.loads((root/'manifest.json').read_text()); rows = rows or select_examples(manifest['windows'])
    records = []
    for row in rows:
        raw = load_state(root, row); plan = student.plan(raw, raw['goal_xyz'], row['id']) if student else None
        fig, axes = plt.subplots(1, 3, figsize=(17, 5), layout='constrained')
        plot_row(axes, raw, row, plan)
        fig.suptitle('多段短 Dijkstra 教师数据预览 | 未训练 | 原 MPC 跟踪不变' if student is None else '教师与学生路线对照 | 不改变跟踪器', fontsize=14)
        name = f'case_{row["id"]:04d}_{row["kind"]}.png'; fig.savefig(output/name, dpi=160); plt.close(fig)
        records.append(dict(id=row['id'], kind=row['kind'], split=row['split'], file=name,
                            selected=row['selected'], initial_away=row['initial_away'],
                            student_selected=plan.selected if plan else None))
    away = [r for r in manifest['windows'] if r['initial_away']]
    if away:
        row = max(away, key=lambda r: r['selected_initial_distance_increase']); raw = load_state(root, row)
        fig, axes = plt.subplots(1, 3, figsize=(17, 5), layout='constrained'); plot_row(axes, raw, row)
        ax = axes[2]; ax.clear(); xyz = raw['node_xyz']; goal = raw['goal_xyz']
        for i in np.flatnonzero(raw['route_length']):
            p = xyz[raw['route_nodes'][i, :raw['route_length'][i]]]
            arc = np.r_[0., np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
            distance = np.linalg.norm(p-goal, axis=1)
            ax.plot(arc, distance-distance[0], lw=2.8 if i == row['selected'] else 1., label=f'#{i}')
        ax.axhline(0., color='#555', lw=.8)
        ax.set(title='先远离 goal，仍可降低完整绕行代价', xlabel='三维弧长 (m)', ylabel='欧氏目标距离变化 (m)'); ax.legend(ncol=2, fontsize=8); ax.grid(alpha=.2)
        fig.savefig(output/'detour_diagnostic.png', dpi=160); plt.close(fig)
    pairs = [r for r in rows if r.get('pair_group')]
    if len(pairs) >= 2:
        pair = pairs[:2]; fig, axes = plt.subplots(2, 3, figsize=(17, 10), layout='constrained')
        for ax, row in zip(axes, pair):
            plot_row(ax, load_state(root, row), row)
        fig.suptitle('同起点、原始最终目标同 XY 不同 Z | 各自 VST local goal 的多段候选', fontsize=14)
        fig.savefig(output/'same_xy_different_z.png', dpi=160); plt.close(fig)
    save(output/'examples.json', dict(manifest_sha256=sha(root/'manifest.json'), trained=student is not None, examples=records))
    if manifest.get('episodes'):
        render_episodes(root, output, manifest)
    hard = [r for r in manifest['windows'] if r['initial_away']]
    hard.sort(key=lambda r: (r['split'] != 'test', -r['selected_initial_distance_increase']))
    if hard:
        chosen = hard[:3]; fig, axes = plt.subplots(len(chosen), 3, figsize=(17, 5*len(chosen)), squeeze=False, layout='constrained')
        for ax, row in zip(axes, chosen):
            plot_row(ax, load_state(root, row), row)
        fig.suptitle('困难绕障监督：真实 GT 查询，先远离 local goal 再绕行 | 未训练学生', fontsize=14)
        fig.savefig(output/'hard_detours.png', dpi=150); plt.close(fig)
    return records


def render_episodes(root, output, manifest):
    """Show complete long-route recursive teacher traces and >=3m intervals."""
    selected = []
    for kind in ('detour', 'up', 'down', 'height_pair'):
        row = next((r for r in manifest['episodes'] if r['complete'] and r['kind'] == kind and r['split'] == 'test'), None)
        if row:
            selected.append(row)
    for row in selected:
        episode = json.loads(Path(row['file']).read_text())
        with np.load(row['schedule_file']) as d:
            gpmp, goals = d['gpmp_xyz'], d['xyz']
        actual = np.array(episode['executed_xyz'])
        fig, axes = plt.subplots(1, 3, figsize=(17, 5), layout='constrained')
        ax = axes[0]
        image = long_background(ax, manifest, row, actual)
        ax.plot(*gpmp[:, :2].T, '--', color='#8b969c', lw=1.4, label='VST + GPMP：只调度 local goal')
        ax.plot(*actual[:, :2].T, color='#1175a6', lw=2, label='递归短 Dijkstra＋GT 评分实际前进')
        ax.scatter(*goals[:, :2].T, marker='*', s=85, color='#bd3884', zorder=5)
        for i, p in enumerate(goals):
            ax.annotate(f'{i}: Z={p[2]:.2f}', p[:2], xytext=(4, 4), textcoords='offset points', fontsize=8)
        ax.set(title='对应物理层的 GT cost 与完整选路', xlabel='世界 X (m)', ylabel='世界 Y (m)'); ax.set_aspect('equal'); ax.legend(fontsize=8)
        fig.colorbar(image, ax=ax, shrink=.8, label='GT trav_cost = native cost / 50')
        ax = axes[1]; x = np.arange(1, len(goals))
        ax.bar(x-.18, episode['interval_chord'], .36, label='两点三维直线距离', color='#2c83ab')
        ax.bar(x+.18, episode['interval_arc'], .36, label='沿参考三维弧长', color='#91b8bd')
        ax.axhline(3., color='#a43663', ls='--', label='3m 下限')
        ax.set(title='尾段合并后，所有间隔均 ≥3m', xlabel='local goal 编号', ylabel='距离 (m)', xticks=x); ax.legend(fontsize=8)
        ax = axes[2]
        s = np.r_[0., np.linalg.norm(np.diff(actual, axis=0), axis=1).cumsum()]
        ax.plot(s, actual[:, 2], color='#1175a6', lw=2, label='实际递归前进高度')
        gpmp_arc = np.r_[0., np.linalg.norm(np.diff(gpmp, axis=0), axis=1).cumsum()]
        ax.plot(gpmp_arc, gpmp[:, 2], '--', color='#8b969c', lw=1.2, label='GPMP 调度参考')
        ax.set(title='高度保留真实物理层', xlabel='各自路线三维弧长 (m)', ylabel='机身参考 Z (m)'); ax.legend(fontsize=8); ax.grid(alpha=.2)
        fig.suptitle(f'测试集 {row["kind"]} | 完整教师 episode #{row["id"]} | 仅图上前进，不代表 MPC/Gazebo 执行', fontsize=13)
        fig.savefig(output/f'long_route_{row["kind"]}.png', dpi=160); plt.close(fig)
    if selected:
        fig, axes = plt.subplots(2, 2, figsize=(13, 12), layout='constrained')
        image = None
        for ax, row in zip(axes.flat, selected):
            episode = json.loads(Path(row['file']).read_text()); actual = np.asarray(episode['executed_xyz'])
            with np.load(row['schedule_file']) as d:
                gpmp, goals = d['gpmp_xyz'], d['xyz']
            image = long_background(ax, manifest, row, actual)
            ax.plot(*gpmp[:, :2].T, '--', color='#444b54', lw=1.5, label='VST + GPMP 调度参考')
            ax.plot(*actual[:, :2].T, color='#0065ca', lw=2.2, label='多段短 Dijkstra＋GT 评分递归前进')
            ax.scatter(*goals[:, :2].T, marker='*', s=80, c='#c62f85', edgecolors='white', linewidths=.4, zorder=6)
            for index, p in enumerate(goals):
                ax.annotate(f'{index}:Z={p[2]:.2f}', p[:2], xytext=(3, 4), textcoords='offset points', fontsize=8,
                            bbox=dict(facecolor='white', alpha=.65, edgecolor='none', pad=.7))
            ax.set(title=f'{row["kind"]} | episode #{row["id"]} | local goal 间隔 ≥3m', xlabel='世界 X (m)', ylabel='世界 Y (m)')
            ax.legend(fontsize=8, loc='best'); ax.set_aspect('equal')
        for ax in axes.flat[len(selected):]:
            ax.set_visible(False)
        fig.colorbar(image, ax=list(axes.flat), shrink=.65, label='GT trav_cost = native cost / 50')
        fig.suptitle('测试集完整选路叠加 GT cost | 灰色为无匹配物理层 | 蓝线为教师递归轨迹，尚未训练学生', fontsize=13)
        fig.savefig(output/'routes_on_cost_field.png', dpi=170); plt.close(fig)


def render_student_episodes(manifest, reports, output):
    """Scheduled full-rollout plots, including failed/stalled student runs."""
    output = Path(output); output.mkdir(parents=True, exist_ok=True); style()
    by_id = {r['id']: r for r in manifest['episodes']}
    for report in reports:
        row = by_id[report['source_episode']]
        with np.load(row['schedule_file']) as data:
            gpmp, goals = data['gpmp_xyz'], data['xyz']
        teacher = np.asarray(json.loads(Path(row['file']).read_text())['executed_xyz'])
        student = np.asarray(report['executed_xyz'])
        fig, axes = plt.subplots(1, 3, figsize=(17, 5), layout='constrained')
        ax = axes[0]
        ax.plot(*gpmp[:, :2].T, '--', c='#a1a7ac', label='VST 调度参考')
        ax.plot(*teacher[:, :2].T, c='#6b9a7d', lw=1.3, label='教师完整递归轨迹')
        ax.plot(*student[:, :2].T, c='#116dac', lw=2.2, label='学生实际前进')
        ax.scatter(*goals[:, :2].T, marker='*', c='#b23580', s=80)
        ax.set(xlabel='世界 X (m)', ylabel='世界 Y (m)', title='完整路线，失败同样保留'); ax.set_aspect('equal'); ax.legend(fontsize=8)
        ax = axes[1]
        for path, name, color in [(teacher, '教师', '#6b9a7d'), (student, '学生', '#116dac')]:
            arc = np.r_[0., np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
            ax.plot(arc, path[:, 2], c=color, label=name)
        ax.set(xlabel='各自三维弧长 (m)', ylabel='机身参考 Z (m)', title='真实物理层高度'); ax.legend(fontsize=8)
        ax = axes[2]; records = report['records']
        ax.step([r['step'] for r in records], [r['local_goal_index'] for r in records], where='post', c='#116dac')
        for transition in report['transitions']:
            ax.axvline(transition['step'], c='#8daf9b', ls=':', alpha=.6)
        ax.set(xlabel='递归决策步', ylabel='当前 local goal 编号', title='到达后切换，不按预测时间跳点')
        fig.suptitle(f'验证 episode #{row["id"]} | {report["reason"]} | 图上递归，未验证跟踪速度', fontsize=13)
        fig.savefig(output/f'student_episode_{row["id"]:04d}.png', dpi=150); plt.close(fig)
