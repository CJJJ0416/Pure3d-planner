"""Fixed-scale before/after, signed-delta and stair-height review figures."""
from pathlib import Path
import csv
import json
import os

from common.paths import ROOT

os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.cache/future_cost/matplotlib'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
import numpy as np

from .core import load_npz, rotation_z
from .pipeline import snapshot_dir


ACTION_NAMES = dict(stop='Hold still', forward='Forward 0.30 m/s',
                    left='Left 0.20 m/s', right='Right 0.20 m/s')


def local_points(coord, case):
    return (coord-np.asarray(case['body_xyz'])) @ rotation_z(case['yaw_rad'])


def points_for_view(prediction, case, side=False):
    xyz = local_points(prediction['coord'], case)
    relative_ground = prediction['coord'][:, 2]-case['support_z_m']
    if side:
        mask = abs(xyz[:, 1]) < .8
    else:
        mask = (relative_ground > -1.5) & (relative_ground < .8)
    rows = np.flatnonzero(mask)
    if len(rows) > 14000:
        rows = rows[np.linspace(0, len(rows)-1, 14000).astype(int)]
    return xyz[rows], prediction['trav_cost'][rows]


def draw_body(ax, prediction, case, side=False):
    p = local_points(prediction['body_xyz'][None], case)[0]
    if side:
        ax.scatter([p[0]], [p[2]+case['body_xyz'][2]-case['support_z_m']],
                   marker='s', s=45, c='white', edgecolors='black', zorder=10)
    else:
        ax.scatter([p[1]], [p[0]], marker='s', s=48, c='white', edgecolors='black', zorder=10)
        ax.plot([0, p[1]], [0, p[0]], color='#202020', lw=1.2, zorder=9)
        ax.arrow(p[1], p[0], 0, .22, width=.018, color='#202020', zorder=9)


def decorate(ax, side=False):
    if side:
        ax.set(xlim=(-1., 3.5), ylim=(-1.6, 1.3), xlabel='Forward x (m)', ylabel='Height above start floor (m)')
    else:
        ax.set(xlim=(2.3, -2.3), ylim=(-1., 3.5), xlabel='Lateral y (m, +left)', ylabel='Forward x (m)')
    ax.set_aspect('equal')
    ax.set_facecolor('#edf1f4')
    ax.grid(alpha=.17)
    ax.tick_params(labelsize=8)


def render_case(cfg, case):
    root = Path(cfg['output'])
    directory = root/case['id']
    horizons = cfg['horizons_s']
    actions = list(cfg['actions'])
    initial = load_npz(snapshot_dir(root, case['id'], 'stop', 0)/'prediction.npz')
    analysis = json.loads((directory/'analysis.json').read_text())
    rows = {(row['action'], row['horizon_s']): row for row in analysis['rows']}
    with plt.rc_context({'font.size': 10, 'axes.titlesize': 10}):
        fig, axes = plt.subplots(4, 4, figsize=(16, 15), constrained_layout=True)
        for i, name in enumerate(actions):
            for j, horizon in enumerate(horizons):
                prediction = initial if not horizon else load_npz(
                    snapshot_dir(root, case['id'], name, horizon)/'prediction.npz')
                xyz, cost = points_for_view(prediction, case)
                axes[i, j].scatter(xyz[:, 1], xyz[:, 0], c=cost, s=3,
                                   cmap='RdYlGn_r', vmin=0, vmax=1, linewidths=0, rasterized=True)
                draw_body(axes[i, j], prediction, case)
                decorate(axes[i, j])
                title = f'{ACTION_NAMES[name]} | t = {horizon:.1f} s'
                if horizon:
                    row = rows[name, horizon]
                    title += f'\nCommon MAE {row["mean_absolute_change"]:.3f} | new {row["new_observed"]}'
                else:
                    title += '\nIdentical common history'
                axes[i, j].set_title(title)
        fig.colorbar(ScalarMappable(Normalize(0, 1), 'RdYlGn_r'), ax=axes,
                     label='Frozen PTv3 + cost head: trav_cost', shrink=.55, pad=.02)
        fig.suptitle(f'{case["id"]} | action-conditioned future observed cost\n'
                     '2.0 s common history | 6 x 6 x 5 m ROI | white square = body | no training\n'
                     'Display: height -1.5 to +0.8 m from start floor. Statistics: all observed XYZ.', fontsize=14)
        fig.savefig(directory/'cost_grid.png', dpi=145)
        plt.close(fig)

        fig, axes = plt.subplots(4, 3, figsize=(14, 14), constrained_layout=True)
        for i, name in enumerate(actions):
            for j, horizon in enumerate(horizons[1:]):
                comparison = load_npz(snapshot_dir(root, case['id'], name, horizon)/'comparison.npz')
                centers = (comparison['world_voxel']+.5)*cfg['local']['voxel_m']
                xyz = local_points(centers, case)
                z = centers[:, 2]-case['support_z_m']
                band = (z > -1.5) & (z < .8)
                common = comparison['common'] & band
                axes[i, j].scatter(xyz[common, 1], xyz[common, 0], c=comparison['delta'][common],
                    cmap='coolwarm', vmin=-.25, vmax=.25, s=5, linewidths=0, rasterized=True)
                for key, color, marker in [('new_observed', '#20a56b', '+'),
                                           ('new_roi', '#9f53ba', '+'), ('cropped', '#dd841a', 'x')]:
                    mask = comparison[key] & band
                    axes[i, j].scatter(xyz[mask, 1], xyz[mask, 0], color=color, marker=marker,
                                       s=5, linewidths=.35, alpha=.65, rasterized=True)
                decorate(axes[i, j])
                row = rows[name, horizon]
                axes[i, j].set_title(f'{ACTION_NAMES[name]} | {horizon:.1f} s minus current\n'
                    f'|delta| P95 {row["absolute_change_p95"]:.3f}, cropped {row["cropped"]}')
        fig.colorbar(ScalarMappable(Normalize(-.25, .25), 'coolwarm'), ax=axes, shrink=.55,
                     extend='both', label='Future - current cost (display clipped at +/-0.25)')
        handles = [Line2D([], [], color=c, marker=m, ls='', label=l) for c, m, l in [
            ('#20a56b', '+', 'New observation inside initial ROI'),
            ('#9f53ba', '+', 'Entered ROI'), ('#dd841a', 'x', 'Left ROI')]]
        fig.legend(handles=handles, loc='outside lower center', ncol=3)
        fig.suptitle(f'{case["id"]} | signed cost changes, coverage shown separately\n'
                     'Blue = lower cost | red = higher cost | missing labels are never zero\n'
                     'Display: height -1.5 to +0.8 m from start floor. Statistics: all observed XYZ.', fontsize=13)
        fig.savefig(directory/'delta_grid.png', dpi=145)
        plt.close(fig)

        fig, axes = plt.subplots(4, 4, figsize=(17, 12), constrained_layout=True)
        for i, name in enumerate(actions):
            for j, horizon in enumerate(horizons):
                pred = initial if not horizon else load_npz(snapshot_dir(root, case['id'], name, horizon)/'prediction.npz')
                xyz, cost = points_for_view(pred, case, side=True)
                axes[i, j].scatter(xyz[:, 0], xyz[:, 2]+case['body_xyz'][2]-case['support_z_m'],
                    c=cost, s=4, cmap='RdYlGn_r', vmin=0, vmax=1, linewidths=0, rasterized=True)
                draw_body(axes[i, j], pred, case, side=True)
                decorate(axes[i, j], side=True)
                axes[i, j].set_title(f'{ACTION_NAMES[name]} | {horizon:.1f} s')
        fig.colorbar(ScalarMappable(Normalize(0, 1), 'RdYlGn_r'), ax=axes, shrink=.55, label='trav_cost')
        fig.suptitle(f'{case["id"]} | stair-height view, lateral band +/-0.8 m', fontsize=15)
        fig.savefig(directory/'height_grid.png', dpi=145)
        plt.close(fig)

        fig = plt.figure(figsize=(15, 10), constrained_layout=True)
        for i, name in enumerate(actions):
            ax = fig.add_subplot(2, 2, i+1, projection='3d')
            prediction = load_npz(snapshot_dir(root, case['id'], name, horizons[-1])/'prediction.npz')
            xyz, cost = points_for_view(prediction, case)
            ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2]+cfg['body_height_m'],
                       c=cost, cmap='RdYlGn_r', vmin=0, vmax=1, s=3, linewidths=0, rasterized=True)
            p = local_points(prediction['body_xyz'][None], case)[0]
            ax.scatter([p[0]], [p[1]], [p[2]+cfg['body_height_m']], color='black', marker='s', s=45)
            ax.set(xlim=(-1, 3.5), ylim=(-2.3, 2.3), zlim=(-1.5, 1), xlabel='Forward x (m)',
                   ylabel='Lateral y (m)', zlabel='Height above start floor (m)', title=f'{ACTION_NAMES[name]} | t = 1.5 s')
            ax.view_init(elev=32, azim=-125)
        fig.suptitle(f'{case["id"]} | future 3D cost at the four branch endpoints\n'
                     'Shown height band: -1.5 to +0.8 m from start floor', fontsize=14)
        fig.savefig(directory/'future_3d.png', dpi=140)
        plt.close(fig)

    flattened = [{key: value for key, value in row.items() if key != 'timing'} for row in analysis['rows']]
    with (directory/'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flattened[0]))
        writer.writeheader()
        writer.writerows(flattened)


def render_summary(cfg, cases):
    root = Path(cfg['output'])
    fig, axes = plt.subplots(len(cases), 2, figsize=(13, 3.5*len(cases)), squeeze=False, constrained_layout=True)
    colors = dict(stop='#333333', forward='#df7a13', left='#1783be', right='#b653aa')
    all_rows = []
    for i, case in enumerate(cases):
        analysis = json.loads((root/case['id']/'analysis.json').read_text())
        all_rows += [dict(case=case['id'], **row) for row in analysis['rows']]
        for action, color in colors.items():
            rows = sorted([r for r in analysis['rows'] if r['action'] == action], key=lambda r: r['horizon_s'])
            t = [0., *[r['horizon_s'] for r in rows]]
            axes[i, 0].plot(t, [0., *[r['mean_absolute_change'] for r in rows]], 'o-', color=color, label=ACTION_NAMES[action])
            axes[i, 1].plot(t, [0, *[r['new_observed'] for r in rows]], 'o-', color=color, label=ACTION_NAMES[action])
        for j in range(2):
            axes[i, j].set(title=case['id'], xlabel='Future horizon (s)')
            axes[i, j].grid(alpha=.2)
        axes[i, 0].set_ylabel('Mean absolute cost change\n(common world voxels)')
        axes[i, 1].set_ylabel('Newly observed voxels\ninside initial ROI')
    axes[0, 1].legend(fontsize=9)
    fig.suptitle('terrain-gentle | frozen Tiny49 future cost supervision | no training', fontsize=15)
    fig.savefig(root/'pilot_summary.png', dpi=145)
    plt.close(fig)
    summary = json.loads((root/'summary.json').read_text()) if (root/'summary.json').exists() else {}
    text = ['# terrain-gentle future-cost pilot', '',
            'Offline MID360 raycasting with exact body/sensor poses. No training, no ROS, no LIO.', '',
            'Cost is recomputed from causal future observations. It is not a trained forecast.', '',
            f'Model: Tiny epoch 49. SHA256: `{cfg["checkpoint_sha256"]}`.', '',
            'All branches start at rest. Common history: 2 s. Future horizons: 0.5 / 1 / 1.5 s.', '',
            '| Case | Action | Horizon | Common MAE | Absolute delta P95 | New observations |',
            '|---|---|---:|---:|---:|---:|']
    for row in all_rows:
        text.append(f'| {row["case"]} | {row["action"]} | {row["horizon_s"]:.1f} | '
                    f'{row["mean_absolute_change"]:.4f} | {row["absolute_change_p95"]:.4f} | {row["new_observed"]} |')
    text += ['', '## Visual review', '', '![Summary](pilot_summary.png)', '']
    for case in cases:
        text += [f'### {case["id"]}', '', f'![Current and future cost]({case["id"]}/cost_grid.png)', '',
                 f'![Signed changes]({case["id"]}/delta_grid.png)', '',
                 f'![Stair height]({case["id"]}/height_grid.png)', '',
                 f'![3D]({case["id"]}/future_3d.png)', '']
    if summary:
        text += ['## Timing', '', 'Includes cold first inference. Raycasting and IO are reported separately.', '',
                 '| Stage | P50 (ms) | P95 (ms) |', '|---|---:|---:|']
        for key in ('knn_s', 'encoding_s', 'head_s', 'stitching_s', 'pipeline_s'):
            phase = summary['timing_s'][key]
            text.append(f'| {key} | {phase["p50"]*1000:.1f} | {phase["p95"]*1000:.1f} |')
        text += ['', 'Capture times below are totals per case. Each case has 20 shared scans and 60 branch scans.', '',
                 '| Case | Raycasting (s) | Map maintenance (s) | Scan writing (s) | Snapshot/KNN/writing (s) |',
                 '|---|---:|---:|---:|---:|']
        for name, values in summary.get('capture_timing_s', {}).items():
            if values:
                text.append(f'| {name} | {values["raycast_s"]:.3f} | {values["map_maintenance_s"]:.3f} | '
                            f'{values["scan_write_s"]:.3f} | {values["snapshot_knn_write_s"]:.3f} |')
    (root/'REPORT.md').write_text('\n'.join(text)+'\n')
