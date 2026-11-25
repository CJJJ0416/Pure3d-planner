"""Versioned local-map route component. Existing MPC owns continuous control."""
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
from scipy.sparse.csgraph import breadth_first_order
import torch

from .network import tensor_input
from .graph import graph_of
from .labels import match_local_goal


@dataclass
class RoutePlan:
    map_version: object
    goal_xyz: np.ndarray
    route_nodes: list
    candidates_xyz: list
    predicted_q: np.ndarray
    selected: int | None
    path_xyz: np.ndarray
    reason: str
    timing_ms: dict
    candidate_end_reasons: list = field(default_factory=list)


class RoutePlanner:
    def __init__(self, model):
        self.model = model.eval(); self.key = None; self.encoded = None; self.encodes = 0

    @torch.no_grad()
    def encode_map(self, raw, map_version):
        anchor = raw.get('map_anchor_xyz', raw['start_xyz'])
        key = (map_version, id(raw['node_xyz']), id(raw['node_cost']), id(raw['valid_edges']), tuple(anchor), self.model.ablation)
        if key != self.key:
            device = next(self.model.parameters()).device
            inputs = tensor_input(raw, device, goal_xyz=np.zeros(3, np.float32))
            self.encoded = self.model.encode(inputs); self.key = key; self.encodes += 1
        return self.encoded

    @torch.no_grad()
    def plan(self, raw, local_goal_xyz, map_version, start_node=None, body_xyz=None, body_yaw=None):
        began = perf_counter(); xyz = raw['node_xyz']; goal = np.asarray(local_goal_xyz, np.float32)
        if goal.shape != (3,) or not np.isfinite(goal).all():
            raise ValueError('Expected finite current local goal XYZ')
        def empty(reason):
            return RoutePlan(map_version, goal.copy(), [], [], np.empty(0), None,
                             np.empty((0, 3), np.float32), reason, dict(total=1000*(perf_counter()-began)))
        if not len(xyz):
            return empty('no_legal_prefix')
        start = int(raw['start_node']) if start_node is None else int(start_node)
        if not 0 <= start < len(xyz):
            raise ValueError('Invalid physical start reference')
        body = np.asarray(raw.get('body_xyz', raw['start_xyz']) if body_xyz is None else body_xyz, np.float32)
        yaw = float(raw.get('body_yaw', 0.) if body_yaw is None else body_yaw)
        if body.shape != (3,) or not np.isfinite(body).all() or not np.isfinite(yaw):
            raise ValueError('Expected finite current body XYZ and yaw')
        error = body-goal
        if np.linalg.norm(error[:2]) <= self.model.cfg.local_goal_xy_tolerance and abs(error[2]) <= self.model.cfg.local_goal_z_tolerance:
            return empty('local_goal_reached')
        goal_node = match_local_goal(raw, goal); can_reach = None
        if goal_node >= 0:
            reachable = breadth_first_order(graph_of(raw).T.tocsr(), goal_node, directed=True, return_predecessors=False)
            can_reach = np.zeros(len(xyz), bool); can_reach[reachable] = True
            if not can_reach[start]:
                return empty('no_legal_prefix')
        tick = perf_counter(); encoded = self.encode_map(raw, map_version)
        timing = dict(encoding=1000*(perf_counter()-tick)); device = encoded['h'].device
        goal_t = torch.as_tensor(goal, device=device); body_t = torch.as_tensor(body, device=device)
        yaw_t = torch.as_tensor(yaw, dtype=torch.float32, device=device)
        tick = perf_counter(); paths, _, reasons = self.model.decode(encoded, start, goal_t, body_t, yaw_t)
        timing['decoding'] = 1000*(perf_counter()-tick); tick = perf_counter()
        q = self.model.score(encoded, paths, start, goal_t)['q'].cpu().numpy()
        timing['scoring'] = 1000*(perf_counter()-tick)
        legal = [i for i, path in enumerate(paths) if len(path) >= 2 and np.isfinite(q[i])
                 and (can_reach is None or can_reach[path[-1]])]
        chosen = min(legal, key=lambda i: q[i]) if legal else None
        path = xyz[paths[chosen]].copy() if chosen is not None else np.empty((0, 3), np.float32)
        reason = 'rolling_prefix' if chosen is not None else 'no_legal_prefix'
        timing['total'] = 1000*(perf_counter()-began)
        return RoutePlan(map_version, goal.copy(), paths, [xyz[p].copy() for p in paths], q,
                         chosen, path, reason, timing, reasons)
