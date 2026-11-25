"""Local-goal-only graph policy. Control remains in the existing MPC.

The value function sees map, endpoint and local goal only. It cannot read paid
prefix cost, mode ID, final goal, odometry velocity or a privileged GT field.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import breadth_first_order
import torch
from torch import nn
from torch.nn import functional as F

from planner.costnav_mpc.learning.physical_field.model import MessageLayer, mlp
from planner.costnav_mpc.geometry.candidates import resample_path
from . import MODEL_TYPE
from .config import Config
from .graph import graph_of


def farthest(xyz, count):
    if len(xyz) <= count:
        return np.arange(len(xyz), dtype=np.int64)
    chosen = []; distance = np.full(len(xyz), np.inf); at = int(np.square(xyz).sum(1).argmin())
    for _ in range(count):
        chosen.append(at); distance = np.minimum(distance, np.square(xyz-xyz[at]).sum(1))
        distance[chosen] = -1.; at = int(distance.argmax())
    return np.asarray(chosen)


def tensor_input(raw, device='cpu', body_xyz=None, body_yaw=None, start_node=None, goal_xyz=None):
    """Explicit input allowlist. Dataset labels/metadata are never forwarded."""
    xyz = np.asarray(raw['node_xyz'], np.float32); graph = graph_of(raw)
    start = int(raw['start_node']) if start_node is None else int(start_node)
    anchor = np.asarray(raw.get('map_anchor_xyz', raw['start_xyz']), np.float32)
    body = raw.get('body_xyz', raw['start_xyz']) if body_xyz is None else body_xyz
    yaw = raw.get('body_yaw', 0.) if body_yaw is None else body_yaw
    goal = raw['goal_xyz'] if goal_xyz is None else goal_xyz
    values = dict(node_xyz=xyz, node_cost=raw['node_cost'], edge_index=raw['edge_index'], edge_valid=raw['edge_valid'],
                  map_anchor_xyz=anchor, body_xyz=np.asarray(body, np.float32), body_yaw=np.float32(yaw),
                  goal_xyz=np.asarray(goal, np.float32))
    result = {k: torch.as_tensor(v, device=device) for k, v in values.items()}
    result['edge_index'] = result['edge_index'].long()
    reached = breadth_first_order(graph, start, directed=True, return_predecessors=False)
    first = reached[farthest(xyz[reached]-anchor, 64)]
    all_ids = farthest(xyz-anchor, 128)
    tokens = list(dict.fromkeys(np.r_[first, all_ids].tolist()))[:128]
    result.update(token_ids=torch.as_tensor(tokens, device=device, dtype=torch.long), start_node=start,
                  neighbors=[graph.indices[graph.indptr[i]:graph.indptr[i+1]].tolist() for i in range(len(xyz))])
    return result


class LightRouteStudent(nn.Module):
    model_type = MODEL_TYPE

    def __init__(self, cfg=Config()):
        super().__init__(); self.cfg = cfg; self.ablation = None; h = cfg.hidden
        self.node = mlp(5, h); self.messages = nn.ModuleList([MessageLayer(h), MessageLayer(h)])
        layer = nn.TransformerEncoderLayer(h, cfg.heads, 2*h, dropout=.1, batch_first=True, norm_first=True)
        self.context = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.cross = nn.MultiheadAttention(h, cfg.heads, batch_first=True); self.norm = nn.LayerNorm(h)
        self.actor_goal = mlp(9, h); self.modes = nn.Embedding(cfg.modes, h)
        self.initial = mlp(3*h, h); self.recurrent = nn.GRUCell(2*h, h); self.action = mlp(3*h+6, 1)
        self.value_goal = mlp(6, h); self.value_attention = nn.MultiheadAttention(h, cfg.heads, batch_first=True)
        self.value_head = mlp(2*h+6, 1)

    def encode(self, data):
        xyz, cost = data['node_xyz'].float(), data['node_cost'].float()
        anchor = data['map_anchor_xyz'].float(); scale = xyz.new_tensor([self.cfg.width/2, self.cfg.width/2, self.cfg.height/2])
        relative = (xyz-anchor)/scale
        if self.ablation == 'map_z':
            relative = relative.clone(); relative[:, 2] = 0.
        h = self.node(torch.cat((relative, cost[:, None], (cost <= self.cfg.cost_limit).float()[:, None]), 1))
        edge = data['edge_index']; a, b = edge; delta = xyz[b]-xyz[a]
        if self.ablation == 'map_z':
            delta = delta.clone(); delta[:, 2] = 0.
        features = torch.cat((delta, delta.norm(dim=1)[:, None], ((cost[a]+cost[b])/2)[:, None], data['edge_valid'].float()[:, None]), 1)
        for layer in self.messages:
            h = layer(h, edge, features)
        tokens = self.context(h[data['token_ids']][None]); enriched = []
        for part in h.split(2048):
            context, _ = self.cross(part[None], tokens, tokens, need_weights=False)
            enriched.append(self.norm(part+context[0]))
        return dict(h=torch.cat(enriched), xyz=xyz, xyz_numpy=xyz.detach().cpu().numpy(), cost=cost,
                    anchor=anchor, scale=scale, tokens=tokens, neighbors=data['neighbors'])

    def goal_context(self, encoded, body_xyz, body_yaw, goal):
        delta = goal-body_xyz
        if self.ablation == 'goal_z':
            delta = delta.clone(); delta[2] = 0.
        unit = delta/delta.norm().clamp_min(1e-6)
        features = torch.cat((delta/encoded['scale'], unit, delta.norm().log1p()[None], body_yaw.sin()[None], body_yaw.cos()[None]))
        return self.actor_goal(features)

    def query_value(self, encoded, nodes, goal):
        """log(1+V) independent of prefix, current odometry and mode identity."""
        ids = torch.as_tensor(nodes, dtype=torch.long, device=encoded['h'].device)
        if ids.ndim != 1 or bool(((ids < 0) | (ids >= len(encoded['xyz']))).any()):
            raise ValueError('Invalid physical value-query nodes')
        goal = torch.as_tensor(goal, device=ids.device, dtype=encoded['xyz'].dtype)
        delta = goal-encoded['anchor']
        if self.ablation == 'goal_z':
            delta = delta.clone(); delta[2] = 0.
        embedding = self.value_goal(torch.cat((delta/encoded['scale'], delta/delta.norm().clamp_min(1e-6))))
        context, _ = self.value_attention(embedding[None, None], encoded['tokens'], encoded['tokens'], need_weights=False)
        p = encoded['xyz'][ids]
        relative = (p-encoded['anchor'])/encoded['scale']; difference = (goal-p)/encoded['scale']
        if self.ablation == 'map_z':
            relative = relative.clone(); relative[:, 2] = 0.
            difference = difference.clone(); difference[:, 2] = (goal[2]-encoded['anchor'][2])/encoded['scale'][2]
        if self.ablation == 'goal_z':
            difference = difference.clone(); difference[:, 2] = 0.
        features = torch.cat((encoded['h'][ids], context[0].expand(len(ids), -1), relative, difference), 1)
        return F.softplus(self.value_head(features).flatten())

    def choices(self, encoded, current, visited, arc):
        p = encoded['xyz_numpy']; available = [n for n in encoded['neighbors'][current] if n not in visited]
        fits = [n for n in available if arc+np.linalg.norm(p[n]-p[current]) <= self.cfg.max_arc+1e-5]
        return fits, bool(available)

    def action_logits(self, encoded, current, choices, hidden, context, goal):
        ids = torch.as_tensor(choices, device=hidden.device, dtype=torch.long); p = encoded['xyz']
        delta = (p[ids]-p[current])/encoded['scale']; difference = (goal-p[ids])/encoded['scale']
        if self.ablation == 'map_z':
            delta = delta.clone(); delta[:, 2] = 0.
            difference = difference.clone(); difference[:, 2] = (goal[2]-encoded['anchor'][2])/encoded['scale'][2]
        if self.ablation == 'goal_z':
            difference = difference.clone(); difference[:, 2] = 0.
        features = torch.cat((hidden.expand(len(ids), -1), encoded['h'][ids], context.expand(len(ids), -1), delta, difference), 1)
        return self.action(features).flatten()

    def decode(self, encoded, start, goal, body_xyz, body_yaw, forced=None):
        context = self.goal_context(encoded, body_xyz, body_yaw, goal)
        paths, losses, reasons = [], [], []
        for mode in range(self.cfg.modes):
            teacher = None if forced is None else forced[mode]
            if forced is not None and (teacher is None or len(teacher) < 2):
                paths.append([start]); reasons.append('unmatched_teacher'); continue
            hidden = self.initial(torch.cat((encoded['h'][start], context, self.modes.weight[mode])))
            path, visited, arc, per_path = [start], {start}, 0., []
            reason = 'horizon'
            for step in range(self.cfg.max_nodes-1):
                current = path[-1]
                if bool((encoded['xyz'][current]-goal).norm().detach() <= self.cfg.goal_tolerance):
                    reason = 'local_goal_reached'; break
                if teacher is not None and step+1 >= len(teacher):
                    reason = 'teacher_boundary'; break
                choices, available = self.choices(encoded, current, visited, arc)
                if not choices:
                    reason = 'horizon' if available else 'observed_limit'; break
                hidden = self.recurrent(torch.cat((encoded['h'][current], context)), hidden)
                logits = self.action_logits(encoded, current, choices, hidden, context, goal)
                if teacher is None:
                    action = int(logits.argmax())
                else:
                    nxt = int(teacher[step+1])
                    if nxt not in choices:
                        raise ValueError('Teacher action violates a physical/budget mask')
                    action = choices.index(nxt)
                    per_path.append(F.cross_entropy(logits[None], torch.tensor([action], device=logits.device)))
                nxt = choices[action]
                arc += float(np.linalg.norm(encoded['xyz_numpy'][nxt]-encoded['xyz_numpy'][current]))
                path.append(nxt); visited.add(nxt)
            paths.append(path); reasons.append(reason)
            if per_path:
                losses.append(torch.stack(per_path).mean())
        loss = torch.stack(losses).mean() if losses else encoded['h'].sum()*0.
        return paths, loss, reasons

    def score(self, encoded, paths, start, goal, *unused):
        endpoints = [p[-1] for p in paths]; log_v = self.query_value(encoded, endpoints, goal)
        prefix = []
        for path in paths:
            ids = torch.as_tensor(path, device=log_v.device, dtype=torch.long)
            p, c = encoded['xyz'][ids], encoded['cost'][ids]
            prefix.append(((p[1:]-p[:-1]).norm(dim=1)*(1+4*(c[1:]+c[:-1])/2)).sum())
        actual = torch.stack(prefix)
        return dict(log_remaining=log_v, prefix=actual, q=actual+torch.expm1(log_v))


def _sample(path, xyz):
    p = xyz[path]
    return np.repeat(p, 24, axis=0) if len(p) == 1 else resample_path(p, 24)


def match_routes(free_paths, teachers, xyz):
    valid = [i for i, p in enumerate(teachers) if len(p) >= 2]
    forced = [None]*len(free_paths)
    if not valid:
        return forced
    cost = np.zeros((len(free_paths), len(valid)))
    for i, free in enumerate(free_paths):
        edges_a = set(zip(free[:-1], free[1:]))
        for j, index in enumerate(valid):
            teacher = teachers[index]; edges_b = set(zip(teacher[:-1], teacher[1:]))
            rms = np.sqrt(np.mean(np.sum((_sample(free, xyz)-_sample(teacher, xyz))**2, axis=1)))/3.
            similarity = len(edges_a & edges_b)/max(1, len(edges_a | edges_b))
            cost[i, j] = rms+1-similarity
    a, b = linear_sum_assignment(cost)
    for mode, at in zip(a, b):
        forced[int(mode)] = teachers[valid[int(at)]]
    return forced


def ranking_loss(predicted, truth, temperature):
    if len(truth) < 2:
        return predicted.sum()*0.
    a, b = torch.triu_indices(len(truth), len(truth), offset=1, device=predicted.device)
    valid = abs(truth[a]-truth[b]) > .05
    values = F.softplus(-(truth[b]-truth[a]).sign()*(predicted[b]-predicted[a])/temperature)
    return values[valid].mean() if bool(valid.any()) else predicted.sum()*0.


def training_loss(model, raw, device='cpu'):
    data = tensor_input(raw, device); encoded = model.encode(data)
    start, goal, body, yaw = data['start_node'], data['goal_xyz'], data['body_xyz'], data['body_yaw']
    with torch.no_grad():
        free, _, reasons = model.decode(encoded, start, goal, body, yaw)
    teachers = [p[:n].tolist() if n else [start] for p, n in zip(raw['route_nodes'], raw['route_length'])]
    matched = match_routes(free, teachers, encoded['xyz_numpy'])
    _, generate, _ = model.decode(encoded, start, goal, body, yaw, matched)
    pred = model.score(encoded, teachers, start, goal)
    zero = encoded['h'].sum()*0.; preference = regression = rank = zero
    if bool(raw.get('score_supervised', True)):
        mask = torch.as_tensor(raw.get('score_valid', raw['route_valid']), device=device, dtype=torch.bool)
        target = torch.as_tensor(raw['route_probability'], device=device)[mask]
        preference = -(target*F.log_softmax(-pred['q'][mask]/model.cfg.score_temperature, dim=0)).sum()
        truth_q = torch.as_tensor(raw['route_q'], device=device)[mask]
        rank = ranking_loss(pred['q'][mask], truth_q, model.cfg.score_temperature)
        nodes = torch.as_tensor(raw['value_query_nodes'], device=device, dtype=torch.long)
        valid = torch.as_tensor(raw['value_query_valid'], device=device, dtype=torch.bool)
        values = torch.as_tensor(raw['value_query_target'], device=device)
        if bool(valid.any()):
            regression = F.smooth_l1_loss(model.query_value(encoded, nodes[valid], goal), values[valid].log1p())
        free_score = model.score(encoded, free, start, goal)
        endpoints = np.asarray([p[-1] for p in free]); v = np.asarray(raw['node_value'])[endpoints]
        okay = np.isfinite(v)
        if okay.sum() >= 2:
            indices = torch.as_tensor(np.flatnonzero(okay), device=device)
            gt = free_score['prefix'][indices].detach()+torch.as_tensor(v[okay], device=device)
            rank = (rank+ranking_loss(free_score['q'][indices], gt, model.cfg.score_temperature))/2
            log_targets = F.softmax(-(gt-gt.min())/model.cfg.score_temperature, dim=0)
            preference = (preference-(log_targets*F.log_softmax(-free_score['q'][indices]/model.cfg.score_temperature, dim=0)).sum())/2
    generate_weight = 1. if bool(raw.get('score_supervised', True)) else model.cfg.auxiliary_generation_weight
    total = generate_weight*generate+.5*(preference+regression+rank)
    return total, dict(route=generate, preference=preference, value=regression, ranking=rank), dict(
        encoded=encoded, free_paths=free, reasons=reasons, route_loss=generate, **pred)
