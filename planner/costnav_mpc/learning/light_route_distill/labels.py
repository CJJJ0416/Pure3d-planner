"""Observable local value targets, with explicit generation-only auxiliary masks."""
import numpy as np
from scipy.sparse.csgraph import dijkstra

from .config import Config
from .graph import graph_of, teacher_candidates


def match_local_goal(raw, goal):
    xyz = raw['node_xyz']; d = xyz-np.asarray(goal)
    ids = np.flatnonzero((np.linalg.norm(d[:, :2], axis=1) <= .051)
                         & (abs(d[:, 2]) <= .075) & (raw['node_cost'] <= .300001))
    return int(ids[np.argmin(np.linalg.norm(d[ids], axis=1))]) if len(ids) else -1


def local_values(raw, goal):
    g = graph_of(raw); node = match_local_goal(raw, goal)
    if node < 0:
        return np.full(len(raw['node_xyz']), np.inf), -1, 'goal_outside_or_unobserved'
    value = dijkstra(g.T.tocsr(), directed=True, indices=node)
    status = 'local_connected' if np.isfinite(value[int(raw['start_node'])]) else 'goal_disconnected'
    return value, node, status


def value_queries(raw, value, goal_node, rng, cfg=Config()):
    n = cfg.value_queries; start = int(raw['start_node'])
    nodes = np.full(n, start, np.int32); valid = np.zeros(n, bool); labels = np.full(n, np.inf, np.float32)
    finite = np.isfinite(value)
    if goal_node < 0 or not finite[start]:
        return nodes, labels, valid
    candidates = np.flatnonzero(finite); a, b = raw['edge_index']
    near_risk = np.unique(a[finite[a] & (raw['node_cost'][b] > cfg.cost_limit)])
    rng.shuffle(near_risk); rng.shuffle(candidates)
    order = list(dict.fromkeys([start, int(goal_node)]+near_risk[:32].tolist()+candidates.tolist()))[:n]
    nodes[:len(order)] = order; valid[:len(order)] = True; labels[:len(order)] = value[order]
    return nodes, labels, valid


def label_routes(raw, goal, oracle=None, split='train', cfg=Config(), rng=None):
    rng = np.random.default_rng(cfg.seed) if rng is None else rng
    local, goal_node, scope = local_values(raw, goal)
    supervised = scope == 'local_connected'
    global_ids = None; teacher_v = local
    if not supervised:
        if oracle is None:
            raise ValueError(scope)
        global_ids = oracle.match_many(raw['node_xyz']); full, _ = oracle.remaining(goal, split)
        teacher_v = np.full(len(global_ids), np.inf)
        found = global_ids >= 0; teacher_v[found] = full[global_ids[found]]
        if not np.isfinite(teacher_v[int(raw['start_node'])]):
            raise ValueError('auxiliary_goal_not_GT_reachable')
    g, rows, metrics = teacher_candidates(raw, goal, cfg, teacher_v)
    if not rows:
        raise ValueError('no_teacher_prefix_not_a_STOP_label')
    chains = np.full((cfg.modes, cfg.max_nodes), -1, np.int32)
    lengths = np.zeros(cfg.modes, np.int32); physical_valid = np.zeros(cfg.modes, bool)
    breaks = np.full((cfg.modes, cfg.max_nodes+1), -1, np.int32)
    light = np.zeros(cfg.modes, np.float32); prefix = np.zeros(cfg.modes, np.float32)
    teacher_q = np.full(cfg.modes, np.inf); arc = np.zeros(cfg.modes, np.float32)
    remaining = np.full(cfg.modes, np.inf, np.float32); score_valid = np.zeros(cfg.modes, bool)
    for i, row in enumerate(rows):
        path = row['node_path']; p = raw['node_xyz'][path]
        if len(path) > cfg.max_nodes or len(path) < 2:
            raise ValueError('invalid_teacher_path_length')
        if len(set(path.tolist())) != len(path) or not all(g[a, b] > 0 for a, b in zip(path[:-1], path[1:])):
            raise ValueError('illegal_teacher_edge_or_loop')
        chains[i, :len(path)] = path; lengths[i] = len(path); physical_valid[i] = True
        breaks[i, :len(row['segment_ends'])] = row['segment_ends']
        light[i] = row['score']; arc[i] = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
        prefix[i] = sum(float(g[a, b]) for a, b in zip(path[:-1], path[1:]))
        teacher_q[i] = prefix[i]+teacher_v[path[-1]]
        if supervised and np.isfinite(local[path[-1]]):
            remaining[i] = local[path[-1]]; score_valid[i] = True
    teacher_valid = physical_valid & np.isfinite(teacher_q)
    if not teacher_valid.any():
        raise ValueError('no_teacher_branch_reaches_current_goal')
    minimum = teacher_q[teacher_valid].min()
    near = np.flatnonzero(teacher_valid & (teacher_q <= minimum+1e-4))
    winner = int(near[np.argmax(arc[near])])
    q = np.where(score_valid, prefix+remaining, np.inf).astype(np.float32)
    probability = np.zeros(cfg.modes, np.float32)
    if score_valid.any():
        logits = -(q[score_valid]-q[score_valid].min())/cfg.score_temperature
        probability[score_valid] = np.exp(logits-logits.max()); probability /= probability.sum()
    path = chains[winner, :lengths[winner]]; p = raw['node_xyz'][path]
    distance = np.linalg.norm(p-goal, axis=1)
    station = np.r_[0., np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
    look = min(len(path)-1, max(1, int(np.searchsorted(station, cfg.commit_arc))))
    light_first = int(np.argmax(light[:len(rows)]))
    vn, vt, vm = value_queries(raw, local, goal_node, rng, cfg)
    optimum = float(teacher_v[int(raw['start_node'])])
    stats = dict(modes=len(rows), selected=winner, light_first=light_first,
        global_optimum=optimum, local_optimum=float(local[int(raw['start_node'])]) if supervised else None,
        pool_regret=float(minimum-optimum), original_light_choice_regret=float(teacher_q[light_first]-minimum)
            if teacher_valid[light_first] else None,
        selected_initial_distance_increase=float(distance[look]-distance[0]), initial_away=bool(distance[look]>distance[0]+.02),
        selected_delta_z=float(p[-1, 2]-p[0, 2]), goal_delta_z=float(goal[2]-raw['start_xyz'][2]), goal_node=int(goal_node),
        selected_GT_progress=float(optimum-teacher_v[path[-1]]),
        selected_end_reason='local_goal_reached' if distance[-1] <= cfg.goal_tolerance else 'rolling_prefix',
        legal_edges=True, teacher_search=metrics, value_scope='local' if supervised else 'generation_only_auxiliary',
        score_supervised=supervised, local_goal_status=scope)
    return dict(route_nodes=chains, route_length=lengths, route_segment_ends=breaks, route_valid=physical_valid,
        score_valid=score_valid, score_supervised=np.bool_(supervised), route_light_score=light, route_prefix_cost=prefix,
        route_remaining=remaining, route_q=q, teacher_q=teacher_q.astype(np.float32), route_probability=probability,
        route_arc=arc, selected=np.int32(winner), goal_xyz=np.asarray(goal, np.float32), node_value=local.astype(np.float32),
        value_query_nodes=vn, value_query_target=vt, value_query_valid=vm), stats
