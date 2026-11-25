"""Run real-data interface checks with random weights and no optimizer."""
import json
import time
from pathlib import Path
import numpy as np
import torch
from .config import Config, dump
from .evaluate import tensors
from .model import LayeredRiskValue, MapSession, SupportRef
from .prepare import sha


@torch.no_grad()
def smoke(root, output, device='cpu'):
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text())
    row = next(r for r in manifest['windows'] if r['split'] == 'test' and r['kind'] == 'up')
    cfg = Config()
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(1)
    model = LayeredRiskValue(cfg).eval().to(device)
    data = tensors(root / row['file'], device)
    session = MapSession(model)
    sync = lambda: torch.cuda.synchronize() if str(device).startswith('cuda') else None
    sync()
    begin = time.perf_counter()
    encoded = session.encode(row['id'], data['node_xyz'], data['node_cost'], data['edge_index'].long(), data['edge_valid'], data['start_xyz'])
    sync()
    encode_ms = (time.perf_counter() - begin) * 1000
    refs = SupportRef(data['query_refs'].long(), data['query_fraction'])
    begin = time.perf_counter()
    risk = model.query_risk(encoded, data['query_xyz'], refs)
    values = [model.query_value(encoded, data['query_xyz'], refs, goal) for goal in data['goal_xyz']]
    sync()
    query_ms = (time.perf_counter() - begin) * 1000
    for result in (risk, *values):
        assert all(torch.isfinite(value).all() for value in result.values())
    repeated = model.query_risk(encoded, data['query_xyz'], refs)
    assert all(torch.equal(risk[key], repeated[key]) for key in risk)
    session.encode(row['id'], data['node_xyz'], data['node_cost'], data['edge_index'].long(), data['edge_valid'], data['start_xyz'])
    assert session.encodes == 1
    session.encode(row['id'] + 10000, data['node_xyz'], data['node_cost'], data['edge_index'].long(), data['edge_valid'], data['start_xyz'])
    assert session.encodes == 2
    with np.load(root / row['file']) as saved:
        assert np.ptp(saved['query_xyz'][:, 2]) > .1
    result = dict(passed=True, type='random_weights_interface_check', training_started=False,
                  optimizer_steps=0, checkpoint_written=False, online_entry_changed=False,
                  dataset_manifest_sha256=sha(root / 'manifest.json'), window=row['id'], device=device,
                  parameters=sum(p.numel() for p in model.parameters()), nodes=len(data['node_xyz']),
                  queries=len(refs.nodes), goal_independent_risk=True,
                  same_version_encodes=1, changed_version_encodes=2,
                  cold_encode_ms=encode_ms, risk_plus_three_goals_query_ms=query_ms,
                  timing_scope='single cold interface check, not trained-model benchmark')
    dump(output, result)
    print(json.dumps(result, indent=2))
    return result
