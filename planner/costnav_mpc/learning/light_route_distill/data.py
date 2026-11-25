"""Review-first route dataset, preserving manual goals and complete target pairs."""
import json
from pathlib import Path

import numpy as np

from common.mapping.tomogram import Tomogram
from planner.costnav_mpc.learning.physical_field.config import Config as GeometryConfig
from planner.costnav_mpc.learning.physical_field.geometry import crop, build
from planner.costnav_mpc.learning.physical_field.splits import ownership
from .config import Config
from .graph import GlobalLabels, label_routes, keys

RAW_KEYS = ('raw_cost', 'raw_ground', 'origin', 'resolution', 'alias', 'representative', 'physical_id',
            'node_xyz', 'node_cost', 'edge_index', 'edge_valid', 'valid_edges', 'valid_weight', 'start_xyz', 'start_node')


def local_raw(tomo, owner, body, owner_index=1):
    local, low = crop(tomo, body, allowed=owner == owner_index, cfg=GeometryConfig())
    graph = build(local); start = graph.match(body)
    if start < 0:
        raise ValueError('validation_start_not_in_physical_graph')
    coo = graph.geometry.tocoo()
    return dict(raw_cost=local.cost, raw_ground=local.ground, origin=local.origin,
                resolution=np.float32(local.resolution), alias=graph.alias, representative=graph.representative,
                physical_id=keys(graph.xyz), node_xyz=graph.xyz, node_cost=graph.cost,
                edge_index=np.vstack((coo.row, coo.col)).astype(np.int64),
                edge_valid=(np.asarray(graph.valid[coo.row, coo.col]).ravel() > 0).astype(np.float32),
                valid_edges=np.vstack((graph.source, graph.target)).astype(np.int32),
                valid_weight=graph.valid[graph.source, graph.target].A1.astype(np.float32),
                start_xyz=graph.xyz[start], start_node=np.int32(start))


def build_record(raw, goal, oracle, split, rng):
    labels, stats = label_routes(raw, goal, oracle, split, rng=rng)
    state = dict(raw, **labels, map_anchor_xyz=np.asarray(raw.get('map_anchor_xyz', raw['start_xyz']), np.float32),
                 body_xyz=np.asarray(raw.get('body_xyz', raw['start_xyz']), np.float32),
                 body_yaw=np.float32(raw.get('body_yaw', 0.)))
    state.pop('motion', None)
    return state, stats


def validation_context(map_path, scene_path, root, cache_root=None):
    tomo = Tomogram.read(map_path); scene = json.loads(Path(scene_path).read_text())
    allocation = {r['id']: ('excluded' if r['kind'] == 'spiral' else 'validation') for r in scene['stairs']}
    assigned, entity = ownership(tomo, scene, allocation, Config().validation_seed)
    # A separate map is entirely validation-owned, apart from excluded spirals.
    owner = np.ones(tomo.cost.shape, np.int8)
    owner[(assigned < 0) | ~np.isfinite(tomo.ground)] = -1
    file = root/'validation_owner.npy'; np.save(file, owner)
    oracle = GlobalLabels(map_path, Path(cache_root)/'validation' if cache_root else root/'gt_cache/validation', file)
    entities = entity[tuple(oracle.representative.T)]
    return tomo, scene, owner, oracle, entities


def load_state(root, row):
    with np.load(Path(root)/row['file']) as data:
        return {key: np.array(data[key], copy=True) for key in data.files}
