"""Display GT and learned cost/value on the same route-associated layer."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
import torch

from planner.costnav_mpc.learning.physical_field.config import Config
from planner.costnav_mpc.learning.layered_risk_value.model import LayeredRiskValue, SupportRef
from planner.costnav_mpc.learning.layered_risk_value.runtime import WindowDataset, to_device


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--examples', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(1)
    saved = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    manifest = json.loads((args.dataset/'manifest.json').read_text())
    fingerprint = hashlib.sha256((args.dataset/'manifest.json').read_bytes()).hexdigest()
    if saved['dataset_sha256'] != fingerprint:
        raise ValueError('Checkpoint and preview dataset fingerprint do not agree')
    preview = json.loads(args.examples.read_text())
    if saved['stage'] != preview['stage']:
        raise ValueError('Path examples and checkpoint must use the same curriculum stage')
    model = LayeredRiskValue(Config(**saved['config'])).to(args.device).eval()
    model.load_state_dict(saved['model'], strict=True)
    stage = saved['stage']
    records = []
    for kind in ('detour', 'up', 'down', 'height_pair'):
        records.append(next(r for r in preview['examples'] if r['kind'] == kind))
    rows = {r['id']: r for r in manifest['windows']}
    data = WindowDataset(args.dataset, [rows[r['id']] for r in records])
    args.output.mkdir(parents=True, exist_ok=True)
    files = []
    for i, record in enumerate(records):
        cpu = data[i]
        d = to_device(cpu, args.device)
        encoded = model.encode_many([d])[0]
        ids = torch.arange(len(d['node_xyz']), device=args.device)
        refs = SupportRef(torch.stack((ids, ids), -1), d['node_cost'].new_zeros(len(ids)))
        risk = model.query_risk(encoded, d['node_xyz'], refs)
        value = model.query_value(encoded, d['node_xyz'], refs, d['goal_xyz'][stage])
        xyz = cpu['node_xyz'].numpy()
        path = np.asarray(record['selected_xyz'])
        reference = path if path.ndim == 2 and len(path) else cpu['start_xyz'].numpy()[None]
        _, nearest = cKDTree(reference[:, :2]).query(xyz[:, :2])
        dz = np.abs(xyz[:, 2]-reference[nearest, 2])
        origin = xyz[:, :2].min(0)
        ij = np.rint((xyz[:, :2]-origin)/.1).astype(int)
        shape = ij.max(0)+1
        key = ij[:, 0]*shape[1]+ij[:, 1]
        order = np.lexsort((cpu['node_cost'].numpy(), dz, key))
        _, first = np.unique(key[order], return_index=True)
        chosen = order[first]
        chosen = chosen[dz[chosen] <= .3]
        extent = [origin[0]-.05, origin[0]+(shape[0]-.5)*.1,
                  origin[1]-.05, origin[1]+(shape[1]-.5)*.1]
        gt_value = cpu['node_value'][stage].numpy()
        pred_value = torch.expm1(value['log_value']).cpu().numpy()
        pred_reachable = value['reachable'].cpu().numpy() >= .5
        traversable = cpu['node_cost'].numpy() <= .3
        finite = gt_value[np.isfinite(gt_value)]
        vmax = max(1., float(np.percentile(finite, 95))) if len(finite) else 1.
        values = [cpu['node_cost'].numpy(), risk['cost'].cpu().numpy(),
                  np.where(np.isfinite(gt_value), gt_value, np.nan),
                  np.where(traversable & pred_reachable, pred_value, np.nan)]
        titles = ['GT trav_cost = cost / 50', 'Learned cost',
                  'GT remaining value (gray: disconnected)',
                  'Learned value (masked by predicted reachability)']
        fig, axes = plt.subplots(2, 2, figsize=(11, 10), layout='constrained')
        for k, (ax, array, title) in enumerate(zip(axes.flat, values, titles)):
            field = np.full(shape, np.nan, np.float32)
            field[ij[chosen, 0], ij[chosen, 1]] = array[chosen]
            cmap = plt.get_cmap('RdYlGn_r' if k < 2 else 'viridis').copy()
            cmap.set_bad('#dce0e3')
            mark = ax.imshow(field.T, origin='lower', extent=extent, cmap=cmap,
                             vmin=0, vmax=1 if k < 2 else vmax, interpolation='nearest')
            if path.ndim == 2 and len(path) > 1:
                ax.plot(*path[:, :2].T, c='#1385d0' if k < 2 else '#ef7588', lw=2.1)
            start, goal = cpu['start_xyz'].numpy(), np.asarray(record['goal_xyz'])
            ax.scatter(*start[:2], marker='s', c='black', s=45, zorder=5)
            ax.scatter(*goal[:2], marker='*', c='#bd367f', edgecolors='white', s=150, zorder=5)
            ax.set(title=title, xlabel='world X (m)', ylabel='world Y (m)')
            ax.set_aspect('equal')
            fig.colorbar(mark, ax=ax, shrink=.8, extend='max' if k >= 2 else 'neither')
        fig.suptitle(f'{record["kind"]} #{record["id"]} | epoch {saved["epoch"]} | '
                     f'body Z {start[2]:.2f} → {goal[2]:.2f} m\n'
                     'Physical-layer display projection only. Search legality remains graph-constrained.')
        target = args.output/f'{record["kind"]}_{record["id"]}_fields_2d.png'
        fig.savefig(target, dpi=160)
        plt.close(fig)
        files.append(str(target.resolve()))
    (args.output/'index.json').write_text(json.dumps(dict(checkpoint=str(args.checkpoint.resolve()),
         checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
         dataset_sha256=fingerprint, path_examples=str(args.examples.resolve()),
         epoch=saved['epoch'], stage=stage, files=files), indent=2)+'\n')
    print(json.dumps(files))


if __name__ == '__main__':
    main()
