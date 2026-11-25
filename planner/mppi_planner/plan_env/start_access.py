"""MPPI adapters for the shared start-access policy and private query fields."""

from dataclasses import dataclass

import numpy as np
import torch
import yaml
from common.paths import ROOT
from common.planning.start_access import connector_coordinates
from planner.mppi_planner.plan_env.fields import GoalField

from planner.mppi_planner.plan_env.observed_terrain import ObservedTerrain


def online_parameters(cost_limit=None):
    """读取在线起点接入的半径、机身高度和容差参数。"""
    path = ROOT / "Entrance/config/real/costnav.yaml"
    config = dict(yaml.safe_load(path.read_text())["costnav_mpc_planner"]["ros__parameters"])
    if cost_limit is not None:
        config["terrain.cost_limit"] = float(cost_limit)
    return config


@dataclass
class StartAccess:
    """描述一次起点盲区接入的几何与代价插值。"""

    origin: np.ndarray
    anchor: np.ndarray
    cell: np.ndarray
    mask: np.ndarray
    grid_origin: np.ndarray
    resolution: float
    radius: float
    tolerance: float
    cost_limit: float
    anchor_cost: float
    height_tolerance: float = .12
    segment_start: np.ndarray | None = None

    def coordinates(self, xy):
        """把 XY 投影到接入段并返回插值比例与是否豁免。"""
        start = self.origin if self.segment_start is None else self.segment_start
        return connector_coordinates(np.asarray(xy).reshape(-1, 2),
            start, self.anchor, self.tolerance, self.radius, bounds_origin=self.origin)

    def exempt(self, xy):
        """判断给定 XY 是否仍位于起点接入豁免区。"""
        return self.coordinates(xy)[1]

    def cost(self, xy):
        """返回接入段上的虚拟边代价。"""
        fraction, _ = self.coordinates(xy)
        return self.cost_limit + np.clip(fraction, 0.0, 1.0) * (self.anchor_cost - self.cost_limit)

    def valid_paths(self, position, paths):
        """The private connection is forward-only and cannot reopen in a path."""
        xy = np.concatenate((np.broadcast_to(position[:2], (len(paths), 1, 2)), paths), axis=1)
        fraction, active = self.coordinates(xy)
        fraction, active = fraction.reshape(xy.shape[:2]), active.reshape(xy.shape[:2])
        backwards = active[:, 1:] & active[:, :-1] & (np.diff(fraction, axis=1) < -1e-4)
        reentry = active[:, 1:] & ~active[:, :-1]
        return ~(backwards.any(axis=1) | reentry.any(axis=1))

    def record(self):
        """导出接入段的诊断记录。"""
        start = self.origin if self.segment_start is None else self.segment_start
        return dict(
            active=True,
            origin_body=self.origin.tolist(),
            anchor_body=self.anchor.tolist(),
            segment_start_body=start.tolist(),
            radius_m=self.radius,
            distance_m=float(np.linalg.norm(self.anchor - self.origin)),
            remaining_distance_m=float(np.linalg.norm(self.anchor - start)),
            corridor_tolerance_m=self.tolerance,
            height_window_m=self.height_tolerance,
            exempt_cells=int(self.mask.sum()),
            policy="shared bounded one-way initial connection",
        )


class CostNavStartAccess:
    """维护起点盲区接入的生命周期与地图更新。"""

    def __init__(self, config):
        self.config = config
        self.terrain = ObservedTerrain(config)
        self.last_reason = None
        self.map_version = None
        self._candidate_scene = None

    def _native_candidates(self, scene):
        """Index immutable native cells once per cost-map instance."""
        if getattr(self, '_candidate_scene', None) is not scene:
            cells = np.argwhere(scene.tomo.admitted)
            xyz = scene.tomo.xyz(cells).astype(float) + [0., 0., scene.cfg.body_height]
            outgoing = np.zeros(scene.shape, dtype=bool)
            outgoing.flat[scene.src] = True
            self._candidate_scene = scene
            self._candidate_index = cells, xyz, outgoing
        return self._candidate_index

    @property
    def completed(self):
        """起点接入是否已完成并退出豁免。"""
        return self.terrain.entry_complete

    def update(self, scene, cloud, position, goal, key):
        """在新 cost/位置/目标下更新或建立起点接入。"""
        self.map_version = key
        if not scene.has_graph:
            self.last_reason = 'no_low_cost_graph'
            return None
        _, _, outgoing = self._native_candidates(scene)
        cell = scene.native.match_body(position)
        attached = False
        if cell is not None and outgoing[tuple(cell)]:
            matched = scene.tomo.xyz([cell])[0] + [0., 0., scene.cfg.body_height]
            attached = (np.linalg.norm(matched-position) <= self.config['terrain.start_attach_m'] and
                abs(matched[2]-position[2]) <= self.config['local.start_height_window_m'])
            if attached:
                # A native cell match alone does not establish the continuous
                # MPPI start. Use the same nearest and bilinear cost queries
                # as its swept-path and trajectory checks before handoff.
                raw = GoalField(scene.cost, scene.origin, scene.cfg.resolution, np.zeros(3), 0.)
                limit = scene.cfg.raw_limit + 1e-7
                attached = bool(scene.raw([position[:2]])[0] <= limit and
                    raw.query([position[:2]])[0][0] <= limit)
        field = self.terrain.from_body(cloud[:, :3], cloud[:, 3], key,
            np.asarray(position), np.asarray(goal), attached=attached)
        self.last_reason = self.terrain.access_result.reason
        if field.start_anchor is None or self.completed:
            return None
        origin = self.terrain.entry_origin.copy()
        anchor = field.xyz[field.start_anchor].copy()
        cell = self.compatible_cell(scene, anchor, origin)
        if cell is None or np.linalg.norm(anchor[:2] - origin[:2]) < 1e-6:
            self.last_reason = 'no_compatible_native_anchor'
            return None
        matched = scene.tomo.xyz([cell])[0] + [0.0, 0.0, scene.cfg.body_height]
        # Use the admitted Tomogram endpoint in both the geodesic field and
        # the private connector. A sparse centroid can round into a different,
        # high-cost cell after the box refreshes. Keep the same physical patch.
        access = StartAccess(
            origin,
            matched,
            cell,
            None,
            scene.origin,
            scene.cfg.resolution,
            self.config["local.start_blind_radius_m"],
            self.config["local.support_tolerance_m"],
            self.config["terrain.cost_limit"],
            float(scene.layer_cost[tuple(cell)] / 50.0),
            self.config['local.start_height_window_m'],
            np.asarray(position).copy(),
        )
        x, y = np.indices(scene.cost.shape)
        points = scene.origin + np.c_[x.ravel(), y.ravel()] * scene.cfg.resolution
        access.mask = access.exempt(points).reshape(scene.cost.shape)
        return access

    def record(self):
        """Keep failure, anchor and map-version diagnostics visible when inactive."""
        decision = self.terrain.access_result
        value = (dict(active=False, completed=self.completed) if decision is None else decision.record())
        value.update(reason=self.last_reason, map_version=self.map_version, policy='common.planning.start_access')
        if self.last_reason in ('no_low_cost_graph', 'no_compatible_native_anchor'):
            value.update(active=False, status='waiting')
        return value

    def compatible_cell(self, scene, anchor, origin):
        """Match the fixed entry patch to a connected, low-cost native cell.

        Prefer the original sparse anchor. If pooling excludes it, select a
        native endpoint near another node in the same sparse component within
        the configured initial radius and height window.
        """
        if not scene.has_graph:
            return None
        cells, xyz, outgoing = self._native_candidates(scene)
        delta = xyz - anchor
        permitted = (
            (np.linalg.norm(xyz - origin, axis=1) <= self.config["local.start_blind_radius_m"] + 1e-6)
            & (abs(xyz[:, 2] - origin[2]) <= self.config["local.start_height_window_m"])
        )
        # A low-cost isolated hit is insufficient for entry into the route graph.
        permitted &= outgoing[tuple(cells.T)]
        near = ((np.linalg.norm(delta[:, :2], axis=1) <= scene.cfg.resolution + 1e-6)
                & (abs(delta[:, 2]) <= self.config["local.start_height_window_m"]))
        ids = np.flatnonzero(permitted & near)
        if not len(ids):
            # The nearest sparse patch can be excluded by Tomogram pooling.
            # Try another endpoint in the same sparse component, with the
            # same original one-metre and height limits.
            from scipy.sparse.csgraph import connected_components
            from scipy.spatial import cKDTree

            field = self.terrain.field
            if field is None or not len(field.xyz):
                return None
            _, groups = connected_components(field.world.graph, directed=False)
            _, source = field.nodes.query(anchor)
            patch = field.xyz[groups == groups[source]]
            candidates = np.flatnonzero(permitted)
            if not len(candidates):
                return None
            distance, nearest = cKDTree(patch[:, :2]).query(xyz[candidates, :2])
            matching = ((distance <= scene.cfg.resolution + 1e-6)
                        & (abs(patch[nearest, 2]-xyz[candidates, 2]) <= self.config["local.start_height_window_m"]))
            ids = candidates[matching]
        if not len(ids):
            return None
        cost = scene.layer_cost[tuple(cells[ids].T)]
        distance = np.linalg.norm(delta[ids], axis=1)
        best = ids[np.lexsort((cost, distance))[0]]
        return cells[best]


def costnav_start_access(scene, origin, goal=None):
    """One-shot helper for geometry checks. Runtime retains the manager."""
    config = online_parameters(scene.cfg.raw_limit)
    config["local.body_height_m"] = scene.cfg.body_height
    cells = np.argwhere(np.isfinite(scene.ground))
    cloud = np.c_[scene.tomo.xyz(cells), scene.layer_cost[tuple(cells.T)] / 50.0]
    manager = CostNavStartAccess(config)
    try:
        return manager.update(
            scene, cloud, origin, np.asarray(origin) + [2.0, 0.0, 0.0] if goal is None else goal, 1
        )
    finally:
        manager.terrain.surface.close()


class EntryScene:
    """在底层场景上叠加起点接入段代价的包装场景。"""

    def __init__(self, scene, access):
        self.base, self.access = scene, access
        self.cost = scene.cost.copy()
        x, y = np.nonzero(access.mask)
        self.cost[x, y] = access.cost(scene.origin + np.c_[x, y] * scene.cfg.resolution)

    def __getattr__(self, name):
        return getattr(self.base, name)

    def raw(self, xy):
        """查询叠加接入代价后的原始栅格值。"""
        values = self.base.raw(xy).copy()
        mask = self.access.exempt(xy)
        values[mask] = self.access.cost(xy)[mask]
        return values

    def patch(self, center):
        """返回带接入段修正的局部 patch。"""
        return self.base.patch(center)


class EntryRawField:
    """Do not let bilinear padding reintroduce unknown cost on the connector."""

    def __init__(self, field, access):
        self.base, self.access = field, access

    def query(self, xy):
        """查询叠加接入代价后的值与梯度，并把接入段梯度置零。"""
        value, gradient = self.base.query(xy)
        mask = self.access.exempt(xy)
        value[mask] = self.access.cost(xy)[mask]
        gradient[mask] = 0.0
        return value, gradient


class EntryField(torch.nn.Module):
    """在底层代价场上叠加起点接入的查询字段。"""

    def __init__(self, model, access, position):
        super().__init__()
        self.base, self.access, self.position = model, access, np.asarray(position)

    def encode(self, patch):
        """编码局部 patch（接入包装不改变编码器）。"""
        return self.base.encode(patch)

    def query(self, encoded, query):
        """查询叠加接入距离/代价后的字段值与梯度。"""
        distance, cost = self.base.query(encoded, query)
        points = query.detach().cpu().numpy()[..., :2] + self.position[:2]
        mask = torch.as_tensor(self.access.exempt(points).reshape(distance.shape), device=distance.device)
        virtual = torch.as_tensor(
            self.access.cost(points).reshape(cost.shape), device=cost.device, dtype=cost.dtype
        )
        return torch.where(mask, torch.ones_like(distance), distance), torch.where(mask, virtual, cost)


class EntryGoalField:
    """把终点剩余距离与起点接入锚点组合的目标场。"""

    def __init__(self, field, access):
        self.base, self.access = field, access
        self.anchor_remaining = float(field.query([access.anchor[:2]])[0][0])
        self.weight = 1.0 + access.cost_limit + access.anchor_cost

    def __getattr__(self, name):
        return getattr(self.base, name)

    def query(self, xy):
        """查询接入修正后的终点距离场。"""
        points = np.asarray(xy).reshape(-1, 2)
        values, gradient = self.base.query(points)
        exempt = self.access.exempt(points)
        delta = points - self.access.anchor[:2]
        length = np.linalg.norm(delta, axis=1)
        values[exempt] = self.anchor_remaining + self.weight * length[exempt]
        gradient[exempt] = self.weight * delta[exempt] / np.maximum(length[exempt, None], 1e-9)
        return values, gradient
