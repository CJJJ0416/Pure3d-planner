"""Physical topology and GT-only long-horizon route labels.

The global reverse field is a supervision oracle. It is not a student input or
an online route generator. The local graph has exactly the existing VST edges.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix, save_npz, load_npz
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from planner.costnav_mpc.learning.physical_field.config import Config as GeometryConfig
from planner.costnav_mpc.learning.physical_field.geometry import physical_nodes, native_edges
from common.mapping.tomogram import Tomogram
from planner.costnav_mpc.geometry.candidates import CandidateOptions, score_features, backtrack
from planner.costnav_mpc.geometry.spatial_candidates import query
from planner.costnav_mpc.geometry.route_diversity import RouteDiversity
from .config import Config, sha, save


def graph_of(raw):
    s, t = raw['valid_edges']
    return csr_matrix((raw['valid_weight'], (s, t)), shape=(len(raw['node_xyz']),)*2)


def keys(xyz):
    return np.rint(np.asarray(xyz, np.float64)*10000).astype(np.int64)


def structured(a):
    return np.ascontiguousarray(a).view([('x', '<i8'), ('y', '<i8'), ('z', '<i8')]).reshape(-1)


class GlobalLabels:
    def __init__(self, map_path, cache, owner_path=None):
        self.map_path = Path(map_path); self.cache = Path(cache)
        self.identity = dict(map_sha256=sha(self.map_path), body_height=.32, gate=.3,
                             edge_cost_weight=4., geometry_sha256=sha(Path(__file__).resolve().parents[3]/'mppi_planner/learning/layered_risk_value/geometry.py'))
        self.cache.mkdir(parents=True, exist_ok=True)
        meta = self.cache/'manifest.json'
        if meta.exists():
            import json
            if json.loads(meta.read_text())['identity'] != self.identity:
                raise ValueError('GT graph cache fingerprint mismatch')
            with np.load(self.cache/'nodes.npz') as d:
                self.xyz, self.cost, self.representative = d['xyz'], d['cost'], d['representative']
            self.graph = load_npz(self.cache/'graph.npz')
        else:
            tomo = Tomogram.read(map_path); cfg = GeometryConfig()
            xyz, cost, alias, representative = physical_nodes(tomo, cfg)
            s, t = native_edges(tomo, alias, xyz, 15., cfg)
            weights = np.linalg.norm(xyz[s]-xyz[t], axis=1)*(1+4*(cost[s]+cost[t])/2)
            self.xyz, self.cost, self.representative = xyz, cost, representative
            self.graph = csr_matrix((weights, (s, t)), shape=(len(xyz),)*2)
            np.savez(self.cache/'nodes.npz', xyz=xyz, cost=cost, representative=representative)
            save_npz(self.cache/'graph.npz', self.graph)
            save(meta, dict(identity=self.identity, nodes=len(xyz), edges=len(s)))
        self._keys = structured(keys(self.xyz)); self._order = np.argsort(self._keys)
        self._sorted = self._keys[self._order]
        self.owner = None
        if owner_path is not None:
            owner = np.load(owner_path)
            self.owner = owner[tuple(self.representative.T)]
        self._graphs = {}; self._last = None
        self._admitted_ids = np.flatnonzero(self.cost <= .300001)
        self._tree = cKDTree(self.xyz[self._admitted_ids])

    def match_many(self, xyz):
        wanted = structured(keys(xyz)); at = np.searchsorted(self._sorted, wanted)
        safe = np.minimum(at, len(self._sorted)-1)
        result = self._order[safe].copy()
        result[(at == len(self._sorted)) | (self._sorted[safe] != wanted)] = -1
        return result

    def match_goal(self, xyz):
        _, near = self._tree.query(np.asarray(xyz), k=min(8, len(self._admitted_ids)))
        ids = self._admitted_ids[np.atleast_1d(near)]
        d = self.xyz[ids]-np.asarray(xyz)
        keep = (np.linalg.norm(d[:, :2], axis=1) <= .151) & (abs(d[:, 2]) <= .075)
        if not keep.any():
            return -1
        ids = ids[keep]
        return int(ids[np.argmin(np.linalg.norm(self.xyz[ids]-xyz, axis=1))])

    def for_split(self, split):
        if self.owner is None:
            return self.graph
        if split not in self._graphs:
            value = ('train', 'validation', 'test').index(split)
            s = np.repeat(np.arange(len(self.xyz)), np.diff(self.graph.indptr)); t = self.graph.indices
            keep = (self.owner[s] == value) & (self.owner[t] == value)
            self._graphs[split] = csr_matrix((self.graph.data[keep], (s[keep], t[keep])), shape=self.graph.shape)
        return self._graphs[split]

    def remaining(self, goal, split):
        node = self.match_goal(goal)
        if node < 0:
            raise ValueError('goal_xyz_has_no_GT_physical_layer')
        key = (node, split)
        if self._last is None or self._last[0] != key:
            rem, parent = dijkstra(self.for_split(split).T.tocsr(), directed=True, indices=node, return_predecessors=True)
            self._last = (key, rem, parent)
        return self._last[1], node

    def reference_chain(self, start, goal, split):
        remaining, target = self.remaining(goal, split)
        if not np.isfinite(remaining[start]):
            return None
        path = [int(start)]; parent = self._last[2]
        while path[-1] != target:
            following = int(parent[path[-1]])
            if following < 0 or following in path:
                raise ValueError('Invalid reverse GT predecessor chain')
            path.append(following)
        return np.asarray(path, np.int64)


def short_tree(search, start, goal, options, remaining):
    """Expand all short-tree endpoints before supervised branch pruning.

    Unlike the online Light sampler, short-range Euclidean progress cannot
    discard a required detour before the GT long-horizon label is consulted.
    """
    limit = options.horizon_m*(1+4*search.cost_limit)
    distances, parent = dijkstra(search.graph, directed=True, indices=start, return_predecessors=True, limit=limit)
    ancestor = np.where(parent >= 0, parent, np.arange(len(parent))).astype(np.int64)
    edge = np.linalg.norm(search.xyz-search.xyz[ancestor], axis=1)
    sums = np.c_[edge, edge*(search.cost+search.cost[ancestor])/2]
    for _ in range(max(1, len(parent).bit_length())):
        sums = sums+sums[ancestor]; following = ancestor[ancestor]
        if np.array_equal(following, ancestor):
            break
        ancestor = following
    length, integral = sums.T
    error = np.linalg.norm(search.xyz-goal, axis=1)
    valid = np.isfinite(distances) & (length >= options.minimum_length_m) & (length <= options.horizon_m+1e-7)
    valid |= np.isfinite(distances) & (error <= options.goal_tolerance_m) & (length > 1e-8) & (length <= options.horizon_m+1e-7)
    ids = np.flatnonzero(valid)
    if not len(ids):
        return []
    root = search.xyz[start]; direction = goal[:2]-root[:2]
    heading = np.arctan2(direction[1], direction[0])
    offset = search.xyz[ids, :2]-root[:2]
    angles = (np.arctan2(offset[:, 1], offset[:, 0])-heading+np.pi) % (2*np.pi)-np.pi
    sectors = np.floor((angles+np.pi)*16/(2*np.pi)).astype(int) % 16
    radial = length[ids] > (options.minimum_length_m+options.horizon_m)/2
    bins = sectors*2+radial
    light = score_features(abs(root[2]-goal[2])-abs(search.xyz[ids, 2]-goal[2]),
                           np.linalg.norm(root-goal)-error[ids], integral[ids], options.horizon_m, search.cost_limit)
    total = distances[ids]+remaining[ids]
    rounded = np.round(total, 6)
    order = np.lexsort((ids, -length[ids], -light, rounded, bins))
    _, first = np.unique(bins[order], return_index=True)
    selected = order[first]
    selected = selected[np.lexsort((ids[selected], -length[ids[selected]], -light[selected], rounded[selected]))]
    rows = []
    for i in selected[:options.max_candidates]:
        node = int(ids[i]); path = backtrack(parent, start, node)
        rows.append(dict(node_path=path, node_id=node, length_m=float(length[node]), integral_cost_m=float(integral[node]),
                         score=float(light[i]), segment_q=float(total[i])))
    return rows


def teacher_candidates(raw, goal, cfg=Config(), remaining=None):
    graph = graph_of(raw); start = int(raw['start_node']); xyz = raw['node_xyz']
    goal = np.asarray(goal); calls = 0; pools = []
    beam = [dict(node_path=np.array([start], np.int32), segment_ends=[0])]
    for stage in range(cfg.max_segments):
        expanded = []
        for previous in beam:
            path = previous['node_path']; current = int(path[-1])
            budget = cfg.max_arc-previous.get('length_m', 0.)
            if budget <= 1e-5 or len(path) >= cfg.max_nodes:
                expanded.append(previous); continue
            if len(path) > 1 and np.linalg.norm(xyz[current]-goal) <= cfg.goal_tolerance:
                expanded.append(previous); continue
            local_graph = graph
            if len(path) > 1:
                local_graph = graph.copy()
                # A new short search must not return through an earlier segment.
                local_graph.data[np.isin(local_graph.indices, path[:-1])] = np.inf
            search = SimpleNamespace(graph=local_graph, xyz=xyz, cost=raw['node_cost'], up=np.array([0., 0., 1.]),
                                     astar_cost_weight=cfg.edge_cost_weight, cost_limit=cfg.cost_limit)
            horizon = min(cfg.segment_arc, budget)
            options = CandidateOptions(horizon_m=horizon, minimum_length_m=min(.05, horizon),
                                       max_candidates=32, direction_sectors=16)
            generated = (short_tree(search, current, goal, options, remaining) if remaining is not None
                         else query(search, current, goal, options)['candidates'])
            calls += 1
            for row in generated:
                chain = np.r_[path, row['node_path'][1:]]
                if len(chain) > cfg.max_nodes:
                    continue
                p = xyz[chain]; lengths = np.linalg.norm(np.diff(p, axis=0), axis=1)
                length = float(lengths.sum())
                integral = float((lengths*(raw['node_cost'][chain[1:]]+raw['node_cost'][chain[:-1]])/2).sum())
                score = float(score_features(abs(xyz[start, 2]-goal[2])-abs(p[-1, 2]-goal[2]),
                    np.linalg.norm(xyz[start]-goal)-np.linalg.norm(p[-1]-goal), integral,
                    cfg.max_arc, cfg.cost_limit))
                expanded.append(dict(node_path=chain, node_id=int(chain[-1]), length_m=length,
                    integral_cost_m=integral, score=score, segment_ends=previous['segment_ends']+[len(chain)-1],
                    oracle_q=float(length+4*integral+remaining[chain[-1]]) if remaining is not None else 0.))
            if not generated and len(path) > 1:
                expanded.append(previous)
        if not expanded:
            break
        # Supervised teacher only: rank after each short expansion, then retain
        # spatial alternatives. The student never receives this oracle field.
        expanded.sort(key=lambda r: (round(r.get('oracle_q', 0.), 6), -r['length_m'], -r['score'], r['node_id']))
        guides = RouteDiversity(); guides.paths = [xyz[r['node_path']] for r in expanded]
        selected = guides.select_paths(None, None)
        indices = [next(i for i, p in enumerate(guides.paths) if np.array_equal(p, choice))
                   for choice in selected if choice is not None]
        following = [expanded[i] for i in indices]; pools.append(len(expanded))
        unchanged = {tuple(r['node_path']) for r in beam} == {tuple(r['node_path']) for r in following}
        beam = following
        if unchanged:
            break
    if beam and len(beam[0]['node_path']) == 1:
        beam = []
    direction = goal[:2]-xyz[start, :2]; heading = np.arctan2(direction[1], direction[0])
    beam.sort(key=lambda r: ((np.arctan2(*(xyz[r['node_id'], :2]-xyz[start, :2])[::-1])-heading+np.pi) % (2*np.pi),
                             xyz[r['node_id'], 2]))
    return graph, beam, dict(graph_search_calls=calls, short_horizon_m=cfg.segment_arc,
        stages=len(pools), expanded_routes_per_stage=pools, retained_routes=len(beam),
        source='multi-stage short Dijkstra, 16 sectors x 2 radial bands, XYZ path diversity',
        GT_value_used_after_each_short_expansion=remaining is not None, global_oracle_is_student_input=False)


def label_routes(raw, goal, oracle=None, split='train', cfg=Config(), rng=None):
    from .labels import label_routes as label
    return label(raw, goal, oracle, split, cfg, rng)
