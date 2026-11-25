"""Planner-owned one-tree local routes provide curved MPPI initialization."""

import numpy as np

from planner.mppi_planner.plan_env.support_graph.candidates import CandidateOptions, LocalCandidateSearch, resample_path
from planner.mppi_planner.path_searching.spatial_candidates import query as spatial_query
from planner.mppi_planner.traj_utils.motion_state import clip_norm


class SpatialGuides:
    """缓存并更新本组件支撑图产生的多条引导路线。"""

    def __init__(self):
        self.key = None
        self.cached_query = None
        self.paths = []
        self.report = {}
        self.target = None

    def update(self, terrain, state, goal, cloud_key):
        """根据当前地形、状态和目标重建空间候选/引导路径。"""
        field, surface = terrain.field, terrain.surface
        if field is None or field.start_xyz is None or not len(surface.node_xyz):
            self.paths = []
            self.target = None
            self.report = dict(routes=0)
            return
        if self.key != cloud_key:
            xyz = surface.node_xyz + [0.0, 0.0, terrain.config["local.body_height_m"]]
            costs = surface.node_cost.copy()
            self.search = LocalCandidateSearch(
                surface.step_graph, xyz, costs, cost_limit=terrain.config["terrain.cost_limit"]
            )
            self.key, self.cached_query = cloud_key, None
        nodes = field.start_nodes
        distances = np.linalg.norm(self.search.xyz[nodes] - state.position, axis=1)
        start = int(nodes[np.argmin(distances)])
        query = (cloud_key, start, *np.round(goal, 3))
        if query == self.cached_query:
            return
        result = spatial_query(
            self.search, start, np.asarray(goal), CandidateOptions(max_candidates=32, direction_sectors=16)
        )
        self.paths = [self.search.xyz[row["node_path"]] for row in result["candidates"]]
        # CostNav's existing whole-box reverse field supplies the primary
        # continuation. A box-external goal may require a lateral detour before
        # any immediate Euclidean goal progress becomes available.
        primary = field.seed(state.position)
        if len(primary) > 1:
            arc = np.r_[0.0, np.linalg.norm(np.diff(primary, axis=0), axis=1).cumsum()]
            primary = primary[arc <= 3.0 + 1e-7]
            if len(primary) > 1:
                self.paths = [primary] + self.paths[:31]
        self.target = None if not self.paths else self.paths[0][-1].copy()
        self.report = dict(
            routes=len(self.paths),
            query_ms=1000 * result["metrics"]["total_query_s"],
            graph_search_calls=1,
            spatial_horizon_m=3.0,
            source="owned support graph/weights/score + stratified endpoints + local continuation",
            reached_nodes=result["metrics"]["reached_nodes"],
            eligible_endpoints=result["metrics"]["eligible_endpoints"],
            endpoint_selection=result["metrics"]["endpoint_selection"],
            spatial_max_radius_m=(
                max(float(np.linalg.norm(p[-1, :2] - state.position[:2])) for p in self.paths)
                if self.paths
                else 0.0
            ),
            primary_box_exit=bool(field.exit_guidance),
        )
        self.cached_query = query

    def select_paths(self, state, heading):
        """Best continuation plus farthest-first route diversity, as in Light NMS."""
        if not self.paths:
            return [None] * 8
        samples = np.array([resample_path(path, 24) for path in self.paths])
        chosen = [0]
        while len(chosen) < min(8, len(self.paths)):
            separation = np.min(
                [np.sqrt(np.mean(np.sum((samples - samples[i]) ** 2, axis=2), axis=1)) for i in chosen],
                axis=0,
            )
            separation[chosen] = -1.0
            candidate = int(np.argmax(separation))
            if separation[candidate] < 0.25:
                break
            chosen.append(candidate)
        return [self.paths[i] for i in chosen] + [None] * (8 - len(chosen))

    @staticmethod
    def seed(solver, state, path, yaw_controls):
        """把一条空间引导路径转换为 MPPI 分组初值。"""
        cfg = solver.cfg
        points = np.vstack((state.position[:2], path[:, :2]))
        arc = np.r_[0.0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
        unique = np.r_[True, np.diff(arc) > 1e-8]
        arc, points = arc[unique], points[unique]
        if len(points) < 2:
            return None
        velocity, acceleration, position = (
            state.velocity.copy(),
            state.acceleration.copy(),
            state.position[:2].copy(),
        )
        result = yaw_controls.copy()
        progress = 0.0
        for step in range(cfg.horizon):
            distance = np.linalg.norm(points - position, axis=1)
            progress = max(progress, float(arc[np.argmin(distance)]))
            target_arc = min(progress + 0.4, arc[-1])
            target = np.array([np.interp(target_arc, arc, points[:, k]) for k in range(2)])
            delta = target - position
            desired = cfg.speed * delta / max(np.linalg.norm(delta), 1e-9)
            if arc[-1] - progress < 0.4:
                desired *= min(1.0, (arc[-1] - progress) / 0.4)
            # Same norm/jerk projection as the original directional seeds.
            acceleration += clip_norm((desired - velocity) / 0.4 - acceleration, cfg.jerk * cfg.dt)
            acceleration = clip_norm(acceleration, cfg.acceleration)
            before = velocity.copy()
            velocity += acceleration * cfg.dt
            position += (before + velocity) * cfg.dt / 2
            result[step, :2] = acceleration
        return result
