"""Continuous MPC queries over the current gravity-aligned traversability cloud."""

from types import SimpleNamespace

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import dijkstra

from planner.mppi_planner.plan_env.support_graph.config import PlannerConfig
from planner.mppi_planner.plan_env.support_graph.surface import SparseSurfacePlanner, SurfaceOptions

from planner.mppi_planner.plan_env.trajectory_field import VSTTrajectoryField
from common.planning.start_access import StartAccessConfig, StartAccessState, resolve_start_access


class ObservedTrajectoryField(VSTTrajectoryField):
    """Goal-conditioned distances on observed links, with a virtual goal outside them."""

    def __init__(self, world, height_weight, tolerance, bounds, xy_resolution, start_anchor=None):
        super().__init__(world, tolerance=tolerance)
        self.height_weight = height_weight
        self.bounds = bounds
        self.xy_resolution = xy_resolution
        self.start_anchor = start_anchor
        self.start_xyz = None
        self.request = None
        self.observed_remaining = None
        self.observed_successor = None
        self.guidance_remaining = None
        self.guidance_successor = None
        self.goal_observed = False
        self.exit_guidance = False
        self.exit_candidates = np.empty(0, dtype=int)
        self.exit_field = None
        self.risk_revision = None

    @classmethod
    def from_surface(cls, surface, body_height, height_weight, tolerance, bounds):
        """由支撑面节点构造带机身高度与容差的观测地形。"""
        xyz = surface.node_xyz + [0.0, 0.0, body_height]
        cost = surface.node_cost
        graph = surface.step_graph.astype(float)
        graph.eliminate_zeros()
        start = np.repeat(np.arange(len(xyz)), np.diff(graph.indptr))
        end = graph.indices
        graph.data = np.linalg.norm(xyz[end] - xyz[start], axis=1) * (1.0 + cost[start] + cost[end])
        world = SimpleNamespace(body_xyz=xyz, node_cost=cost, graph=graph, edge_source=start, edge_target=end)
        return cls(world, height_weight, tolerance, bounds, surface.options.xy_resolution)

    def with_start_connection(self, origin, anchor, cost_limit):
        """A private, one-way approach from the initial measured body pose."""
        start = len(self.xyz)
        xyz = np.vstack((self.xyz, origin))
        cost = np.r_[self.world.node_cost, cost_limit]
        length = np.linalg.norm(origin - self.xyz[anchor])
        weights = np.r_[self.world.graph.data, length * (1.0 + cost[start] + cost[anchor])]
        edges = np.r_[self.world.graph.indices, anchor]
        offsets = np.r_[self.world.graph.indptr, len(edges)]
        world = SimpleNamespace(
            body_xyz=xyz,
            node_cost=cost,
            graph=csr_matrix((weights, edges, offsets), shape=(start + 1, start + 1)),
            edge_source=np.r_[self.world.edge_source, start],
            edge_target=edges,
        )
        return type(self)(
            world,
            self.height_weight,
            self.tolerance,
            self.bounds,
            self.xy_resolution,
            start_anchor=int(anchor),
        )

    def set_goal(self, goal):
        """设置终点并失效旧的剩余距离缓存。"""
        goal = np.asarray(goal, dtype=float)
        if np.array_equal(goal, self.request):
            return
        self.request = goal.copy()
        self.goal_observed = False
        self.goal = None
        self.invalidate_distances()

    def invalidate_distances(self):
        """清空观测剩余距离/后继节点缓存。"""
        self.observed_remaining = self.observed_successor = None
        self.guidance_remaining = self.guidance_successor = None
        self.exit_candidates = np.empty(0, dtype=int)
        self.exit_field = None

    def reweight(self, risk, covered, revision):
        """按新风险图与覆盖范围重新加权支撑边。"""
        if self.risk_revision == revision:
            return
        # Change route ranking without changing any of the physical graph edges.
        cost = np.where(covered, np.minimum(risk / 2.0, 1.0), self.world.node_cost)
        source, target = self.world.edge_source, self.world.edge_target
        length = np.linalg.norm(self.xyz[target] - self.xyz[source], axis=1)
        weights = length * (1.0 + cost[source] + cost[target])
        self.reverse = csr_matrix((weights, (target, source)), shape=self.world.graph.shape)
        self.risk_revision = revision
        self.invalidate_distances()

    def terminal_field(self, ids, residual):
        # Virtual edges rank possible destinations. The executable graph
        # remains unchanged and cannot traverse these edges.
        """为终点集合计算残差并生成终端代价场。"""
        edges = self.reverse.tocoo()
        augmented = coo_matrix(
            (
                np.r_[edges.data, 3.0 * residual[ids]],
                (np.r_[edges.row, np.full(len(ids), len(self.xyz))], np.r_[edges.col, ids]),
            ),
            shape=(len(self.xyz) + 1, len(self.xyz) + 1),
        ).tocsr()
        distance, successor = dijkstra(
            augmented, directed=True, indices=len(self.xyz), return_predecessors=True
        )
        return distance[:-1], successor[:-1]

    def project(self, positions):
        """把查询点投影到支撑连边并返回插值参数。"""
        link, fraction, offset = super().project(positions)
        if self.start_xyz is not None:
            at_start = (np.asarray(positions).reshape(-1, 3) == self.start_xyz).all(axis=1)
            link[at_start] = self.start_segment
            fraction[at_start] = self.start_fraction
            offset[at_start] = 0.0
        return link, fraction, offset

    def condition_from(self, body, goal_attach, *, start_attach=None):
        """Use exact routes when visible and a global XYZ terminal cost otherwise."""
        self.exit_guidance = False
        segments, fractions, offsets = super().project(body)
        self.start_segment = int(segments[0])
        self.start_fraction = float(fractions[0])
        limit = self.tolerance if start_attach is None else start_attach
        self.start_xyz = (
            self.a[self.start_segment] + self.start_fraction * self.delta[self.start_segment]
            if np.linalg.norm(offsets[0]) <= limit
            else None
        )
        a, b = self.links[self.start_segment]
        self.start_nodes = np.array([a, b])
        fractions_left = np.array([self.start_fraction, 1.0 - self.start_fraction])
        weights = np.array([self.reverse[a, b], self.reverse[b, a]])
        # From an interior point, only the permitted direction reaches its endpoint.
        self.start_cost = np.where(
            (weights > 0.0) | (fractions_left == 0.0), fractions_left * weights, np.inf
        )
        if self.start_xyz is None:
            self.start_cost[:] = np.inf
        error, node = self.nodes.query(self.request)
        terminal_count = len(self.xyz) - int(self.start_anchor is not None)
        if error <= goal_attach and node < terminal_count:
            if self.observed_remaining is None:
                self.observed_remaining, self.observed_successor = dijkstra(
                    self.reverse, directed=True, indices=int(node), return_predecessors=True
                )
            if np.isfinite(self.start_cost + self.observed_remaining[self.start_nodes]).any():
                self.goal = int(node)
                self.remaining = self.observed_remaining
                self.successor = self.observed_successor
                self.goal_observed = True
                return
        self.goal_observed = False
        self.goal = len(self.xyz)
        terminal_nodes = self.xyz[:terminal_count]
        scale = np.array([1.0, 1.0, self.height_weight])
        residual = np.linalg.norm((terminal_nodes - self.request) * scale, axis=1)
        lower, upper = self.bounds
        goal_xy = self.request[:2]
        if np.any((goal_xy < lower) | (goal_xy > upper)):
            xy = terminal_nodes[:, :2]
            outward = (
                ((goal_xy < lower) & (xy <= lower + self.xy_resolution))
                | ((goal_xy > upper) & (xy >= upper - self.xy_resolution))
            ).any(axis=1)
            initial = np.linalg.norm((body - self.request) * scale)
            ids = np.flatnonzero(outward & (residual <= initial - self.xy_resolution))
            if len(ids):
                if self.exit_field is None or not np.array_equal(ids, self.exit_candidates):
                    self.exit_candidates = ids
                    self.exit_field = self.terminal_field(ids, residual)
                remaining, successor = self.exit_field
                if np.isfinite(self.start_cost + remaining[self.start_nodes]).any():
                    self.remaining, self.successor = remaining, successor
                    self.exit_guidance = True
                    return
        if self.guidance_remaining is None:
            self.guidance_remaining, self.guidance_successor = self.terminal_field(
                np.arange(len(terminal_nodes)), residual
            )
        self.remaining = self.guidance_remaining
        self.successor = self.guidance_successor

    def seed(self, position):
        """为起点接入选择代价最小的入口节点。"""
        scores = self.start_cost + self.remaining[self.start_nodes]
        best = int(np.argmin(scores))
        if not np.isfinite(scores[best]):
            return np.asarray([position if self.start_xyz is None else self.start_xyz])
        start = int(self.start_nodes[best])
        chain = [int(start)]
        while 0 <= self.successor[chain[-1]] < len(self.xyz):
            chain.append(int(self.successor[chain[-1]]))
        if np.array_equal(self.start_xyz, self.xyz[start]):
            return self.xyz[chain]
        return np.vstack((self.start_xyz, self.xyz[chain]))


class ObservedTerrain:
    """Cache the latest native surface graph and continuous query index."""

    def __init__(self, config):
        self.config = config
        gate = config["terrain.cost_limit"]
        self.surface = SparseSurfacePlanner(
            PlannerConfig(cost_threshold=gate, dc_input_cost_max=gate, step_edges=False),
            options=SurfaceOptions(slice_dh=config["local.max_neighbor_height_m"]),
        )
        self.key = None
        self.field = None
        self.entry_field = None
        self.access_state = StartAccessState()
        self.access_config = StartAccessConfig(
            radius_m=config['local.start_blind_radius_m'],
            height_tolerance_m=config['local.start_height_window_m'],
            attachment_tolerance_m=config['terrain.start_attach_m'],
            anchor_match_m=self.surface.options.xy_resolution,
            cost_limit=gate)
        self.access_result = None
        self.entry_key = None

    @property
    def entry_origin(self):
        return self.access_state.origin

    @property
    def entry_anchor(self):
        return self.access_state.anchor

    @property
    def entry_complete(self):
        return self.access_state.completed

    def load(self, xyz, cost, key):
        """载入一帧 XYZ/cost 并重建支撑图与查询场。"""
        if key != self.key:
            self.surface.load_arrays(xyz, cost)
            xy = xyz[:, :2]
            self.field = ObservedTrajectoryField.from_surface(
                self.surface,
                self.config["local.body_height_m"],
                self.config["local.height_weight"],
                self.config["local.support_tolerance_m"],
                (xy.min(axis=0), xy.max(axis=0)),
            )
            self.key = key
            self.entry_field = None
        return self.field

    def from_body(self, xyz, cost, key, body, goal, *, attached=None):
        """由机体位置、目标和一帧 cost 构造观测地形。"""
        field = self.load(xyz, cost, key)
        goal_attach = self.config["terrain.goal_attach_m"]
        start_attach = self.config["terrain.start_attach_m"]
        field.set_goal(goal)
        field.condition_from(body, goal_attach, start_attach=start_attach)
        if attached is None:
            entry_limit = start_attach if self.entry_anchor is None else field.tolerance
            attached = field.start_xyz is not None and np.linalg.norm(body-field.start_xyz) <= entry_limit
        decision = resolve_start_access(self.access_state, body, field.xyz,
            field.world.node_cost, np.diff(field.world.graph.indptr) > 0,
            config=self.access_config, map_version=key, attached=attached)
        self.access_result = decision
        if not decision.active:
            self.entry_field = None
            return field
        anchor = decision.candidate_index
        entry_key = (key, decision.revision, anchor, *decision.segment_start)
        if self.entry_field is None or self.entry_key != entry_key:
            self.entry_field = field.with_start_connection(
                decision.segment_start, anchor, self.config["terrain.cost_limit"]
            )
            self.entry_key = entry_key
        self.entry_field.set_goal(goal)
        self.entry_field.condition_from(body, goal_attach, start_attach=start_attach)
        return self.entry_field
