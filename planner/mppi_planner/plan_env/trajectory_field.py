"""Layer-aware XYZ queries on the existing GT VST graph."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


@dataclass
class TrajectoryQuery:
    """在支撑连边上做连续 XYZ 查询的轨迹字段。"""

    cost: np.ndarray
    height: np.ndarray
    distance: np.ndarray
    cost_gradient: np.ndarray
    distance_gradient: np.ndarray
    offset: np.ndarray
    segment: np.ndarray
    fraction: np.ndarray
    valid: np.ndarray


class VSTTrajectoryField:
    """Interpolate only on physical VST links, with a small XYZ query tolerance.

    A rising/falling link represents a reference for body motion between two
    treads. The interpolated height is not a reconstruction of the riser.
    """

    def __init__(self, world, tolerance=0.065):
        self.world = world
        self.tolerance = tolerance
        self.xyz = world.body_xyz
        self.nodes = cKDTree(self.xyz)
        directed = np.column_stack((world.edge_source, world.edge_target))
        self.links = np.unique(np.sort(directed, axis=1), axis=0)
        self.a = self.xyz[self.links[:, 0]]
        self.delta = self.xyz[self.links[:, 1]] - self.a
        self.length2 = np.einsum("ij,ij->i", self.delta, self.delta)
        if not len(self.links) or not (self.length2 > 0).all():
            raise ValueError("Expected valid VST links between distinct physical positions")
        samples = self.a[:, None] + np.linspace(0, 1, 9)[None, :, None] * self.delta[:, None]
        self.samples = cKDTree(samples.reshape(-1, 3))
        self.samples_per_link = samples.shape[1]
        self.reverse = world.graph.T.tocsr()
        self.goal = None

    def set_goal(self, goal):
        """设置终点并缓存其最近支撑节点。"""
        error, index = self.nodes.query(goal)
        if error > 0.35:
            raise ValueError("Local goal does not match a physical VST node")
        if self.goal == index:
            return
        self.goal = int(index)
        self.remaining, self.successor = dijkstra(
            self.reverse, directed=True, indices=self.goal, return_predecessors=True
        )

    def project(self, positions):
        """把三维查询点投影到支撑连边。"""
        points = np.asarray(positions, dtype=float).reshape(-1, 3)
        _, samples = self.samples.query(points, k=min(24, self.samples.n))
        candidates = samples // self.samples_per_link
        delta = self.delta[candidates]
        relative = points[:, None] - self.a[candidates]
        fraction = np.clip(np.sum(relative * delta, axis=2) / self.length2[candidates], 0, 1)
        offsets = relative - fraction[:, :, None] * delta
        nearest = np.einsum("ijk,ijk->ij", offsets, offsets).argmin(1)
        rows = np.arange(len(points))
        link = candidates[rows, nearest]
        t = fraction[rows, nearest]
        offset = offsets[rows, nearest]
        return link, t, offset

    def query(self, positions):
        """查询投影位置上的连续代价与风险。"""
        return self._values(*self.project(positions))

    def continuous(self, query):
        """Check transitions between the queried parts of the physical graph."""
        if not query.valid.all():
            return False
        same = query.segment[1:] == query.segment[:-1]
        movement = np.diff(query.fraction)
        moving = np.flatnonzero(same & (abs(movement) > 1e-4))
        endpoints = self.links[query.segment[moving]]
        forward = movement[moving] > 0
        source = np.where(forward, endpoints[:, 0], endpoints[:, 1])
        target = np.where(forward, endpoints[:, 1], endpoints[:, 0])
        if len(moving) and (np.asarray(self.world.graph[source, target]) <= 0).any():
            return False
        changed = np.flatnonzero(~same)
        if not len(changed):
            return True
        source = self.links[query.segment[changed]]
        target = self.links[query.segment[changed + 1]]
        pairs = (source[:, :, None], target[:, None, :])
        a, b = np.broadcast_arrays(*pairs)
        adjacent = np.asarray(self.world.graph[a.ravel(), b.ravel()]).reshape(a.shape) > 0
        return bool(((a == b) | adjacent).any(axis=(1, 2)).all())

    def _values(self, link, t, offset):
        a, b = self.links[link].T
        direction = self.delta[link] / self.length2[link, None]
        direction *= ((t > 0) & (t < 1))[:, None]
        ca, cb = self.world.node_cost[a], self.world.node_cost[b]
        da, db = self.remaining[a], self.remaining[b]
        reachable = np.isfinite(da) & np.isfinite(db)
        da, db = np.where(reachable, da, 100.0), np.where(reachable, db, 100.0)
        valid = reachable & (np.linalg.norm(offset, axis=1) <= self.tolerance + 1e-7)
        return TrajectoryQuery(
            ca + t * (cb - ca),
            self.a[link, 2] + t * self.delta[link, 2],
            da + t * (db - da),
            direction * (cb - ca)[:, None],
            direction * (db - da)[:, None],
            offset,
            link,
            t,
            valid,
        )

    def seed(self, position):
        """Use the reverse VST field to initialize the optimizer."""
        _, start = self.nodes.query(position)
        chain = [int(start)]
        if not np.isfinite(self.remaining[start]):
            return np.asarray([position])
        while chain[-1] != self.goal:
            chain.append(int(self.successor[chain[-1]]))
        return np.vstack((position, self.xyz[chain]))
