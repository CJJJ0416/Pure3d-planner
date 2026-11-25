"""Fresh-map and cached-field GPU latency, separate from training metrics."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from planner.costnav_mpc.learning.physical_field.config import Config
from planner.costnav_mpc.learning.layered_risk_value.model import LayeredRiskValue
from planner.costnav_mpc.learning.layered_risk_value.runtime import WindowDataset, predictions
from planner.costnav_mpc.learning.layered_risk_value.data import fps


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--samples', type=int, default=100)
    args = parser.parse_args()
    training = json.loads((args.run/'training.json').read_text())
    if not training['complete']:
        raise ValueError('Benchmark after training, to avoid GPU contention')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(1)
    manifest = json.loads((args.dataset/'manifest.json').read_text())
    rows = [r for r in manifest['windows'] if r['split'] == 'validation']
    indices = np.linspace(0, len(rows)-1, min(args.samples, len(rows)), dtype=int)
    data = WindowDataset(args.dataset, [rows[i] for i in indices])
    saved = torch.load(args.run/'best.pt', map_location='cuda', weights_only=True)
    fingerprint = hashlib.sha256((args.dataset/'manifest.json').read_bytes()).hexdigest()
    checkpoint_hash = hashlib.sha256((args.run/'best.pt').read_bytes()).hexdigest()
    if not (saved['dataset_sha256'] == training['dataset_sha256'] == fingerprint):
        raise ValueError('Benchmark dataset does not agree with selected checkpoint')
    if checkpoint_hash != training['selected_checkpoint_sha256']:
        raise ValueError('Selected checkpoint was changed after evaluation')
    cfg = Config(**saved['config'])
    model = LayeredRiskValue(cfg).cuda().eval()
    model.load_state_dict(saved['model'], strict=True)
    stage = saved['stage']
    keys = ('node_xyz', 'node_cost', 'edge_index', 'edge_valid', 'start_xyz', 'token_ids',
            'risk_refs', 'risk_fraction', 'risk_xyz', 'candidate_nodes',
            'goal_visible', 'goal_refs', 'goal_xyz')
    sync = torch.cuda.synchronize
    for i in range(5):
        cpu = data[i % len(data)]
        d = {k: cpu[k].cuda() for k in keys}
        encoded = model.encode_many([d])[0]
        predictions(model, encoded, d, stage)
    sync()
    records = []
    for i, row in enumerate(data.rows):
        start = time.perf_counter()
        cpu = data[i]
        loaded = time.perf_counter()
        token_ids = fps(cpu['node_xyz'].numpy(), cpu['start_xyz'].numpy(), cfg)
        if not np.array_equal(token_ids, cpu['token_ids'].numpy()):
            raise ValueError('Fresh FPS differs from training token identity')
        cpu['token_ids'] = torch.from_numpy(token_ids)
        prepared = time.perf_counter()
        d = {k: cpu[k].cuda() for k in keys}
        sync()
        transferred = time.perf_counter()
        encoded = model.encode_many([d])[0]
        sync()
        encoded_at = time.perf_counter()
        predictions(model, encoded, d, stage)
        sync()
        queried = time.perf_counter()
        repeats = []
        for _ in range(5):
            t = time.perf_counter()
            predictions(model, encoded, d, stage)
            sync()
            repeats.append((time.perf_counter()-t)*1000)
        records.append(dict(id=row['id'], kind=row['kind'], nodes=len(cpu['node_xyz']),
                            load_ms=(loaded-start)*1000, fps_ms=(prepared-loaded)*1000,
                            transfer_ms=(transferred-prepared)*1000,
                            encoding_ms=(encoded_at-transferred)*1000,
                            first_query_ms=(queried-encoded_at)*1000,
                            cached_query_ms=float(np.median(repeats)),
                            fresh_map_total_ms=(queried-start)*1000))
    timing = {}
    for key in records[0]:
        if key.endswith('_ms'):
            values = [r[key] for r in records]
            timing[key] = dict(p50=float(np.percentile(values, 50)),
                               p95=float(np.percentile(values, 95)),
                               p99=float(np.percentile(values, 99)))
    report = dict(device=torch.cuda.get_device_name(), samples=len(records), split='validation',
                  checkpoint_sha256=checkpoint_hash,
                  dataset_sha256=training['dataset_sha256'], stage=stage,
                  query_batch='128 risk + 128 decision values + visible-goal boundary query',
                  scope='GT NPZ load, CPU FPS, H2D, map encoding and queries. Excludes Tomogram conversion, graph construction, search, QP and ROS.',
                  timing=timing, records=records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'records'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
