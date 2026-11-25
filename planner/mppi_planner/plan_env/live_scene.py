"""Online XYZ/trav_cost adapter using the existing Tomogram observation rule."""

from time import perf_counter

import numpy as np
from scipy.sparse.csgraph import dijkstra

from planner.mppi_planner.mppi_opt.config import Config
from planner.mppi_planner.plan_env.distance_teacher import CostDistanceTeacher
from planner.mppi_planner.plan_env.fields import Scene
from common.mapping.tomogram import Tomogram


def _project_down(cost, ground, heights, cost_scale=50.0):
    """Pick the highest surface below each query, keeping missing upper cost unknown."""
    cost = np.asarray(cost, dtype=float)
    ground = np.asarray(ground, dtype=float)
    shape = np.broadcast_shapes(ground.shape[1:], heights.shape)
    hit_height = np.full(shape, -np.inf)
    result = np.ones(shape, dtype=np.float32)
    has_cost = np.zeros(shape, dtype=bool)
    for values, surface in zip(cost, ground):
        below = np.isfinite(surface) & (surface <= heights + 1e-7)
        closer = below & (surface > hit_height + 1e-7)
        same_surface = below & (np.abs(surface - hit_height) <= 1e-7)
        valid = np.isfinite(values) & (values >= 0.0) & (values <= cost_scale)
        normalized = np.where(valid, values / cost_scale, 1.0)
        improve = same_surface & valid & (~has_cost | (normalized < result))
        result = np.where(closer | improve, normalized, result)
        has_cost = np.where(closer, valid, has_cost | (same_surface & valid))
        hit_height = np.where(closer, surface, hit_height)
    result[~has_cost] = 1.0
    hit_height[~np.isfinite(hit_height)] = np.nan
    return result.astype(np.float32), has_cost, hit_height.astype(np.float32)


def gravity_projected_cost(cost, ground, heights, cost_scale=50.0):
    """Query nearest downward surfaces, retaining missing cost on an upper floor."""
    cost = np.asarray(cost, dtype=float)
    ground = np.asarray(ground, dtype=float)
    heights = np.asarray(heights, dtype=float)
    if (
        cost.shape != ground.shape or cost.ndim != 3 or heights.ndim != 1
        or not np.isfinite(heights).all() or not np.isfinite(cost_scale) or cost_scale <= 0
    ):
        raise ValueError("Expected matching layer/XY fields and finite query heights")
    return _project_down(cost[..., None], ground[..., None], heights[None, None, :], cost_scale)


class LiveScene(Scene):
    """在线 cost 点云对应的 Tomogram、支撑图与局部出口场。"""

    def __init__(self, cloud, position, cfg=Config()):
        began = perf_counter()
        observed = Tomogram.observed(
            cloud, position, resolution=cfg.resolution, height_step=0.5, width=6.4, height=5.0
        )
        self.cfg = cfg
        self.origin = observed.origin
        self.ground = observed.ground.astype(float)
        # Only convert representation to native VST's 0..50 range. Network
        # inputs and hard checks keep the original 0..1 predicted cost.
        self.layer_cost = np.where(np.isfinite(observed.cost), observed.cost * 50.0, 50.0)
        plane, valid, _ = gravity_projected_cost(self.layer_cost, self.ground, np.array([position[2]]))
        self.cost = plane[..., 0].astype(float)
        self.observed = valid[..., 0]
        self.teacher = CostDistanceTeacher(self.cost, self.origin, cfg.resolution, robot_radius=cfg.radius)
        self.tomo = Tomogram(
            self.layer_cost * (0.3 / cfg.raw_limit), self.ground, self.origin, cfg.resolution
        )
        self.cache = {}
        self.graph_seconds = 0.0
        self.has_graph = bool((self.cost <= cfg.raw_limit).any())
        if self.has_graph:
            try:
                self._build_graph()
            except (IndexError, ValueError):
                self.has_graph = False
        self.prepare_ms = 1000 * (perf_counter() - began)

    def reachable_from(self, position, start_cell=None):
        """从给定位置计算当前低代价支撑图的可达集合。"""
        if not self.has_graph:
            raise ValueError("no_low_cost_graph")
        start = self.native.match_body(position) if start_cell is None else start_cell
        if start is None:
            raise ValueError("start_has_no_observed_low_cost_cell")
        key = tuple(start)
        if getattr(self, "_reachable_key", None) != key:
            start_id = np.ravel_multi_index(key, self.shape)
            self._reachable = dijkstra(self.reverse.T.tocsr(), directed=True, indices=start_id).reshape(
                self.shape
            )
            self._reachable_key = key
        return self._reachable

    def guided_goal_field(self, goal, position, start_cell=None, height_tolerance=0.12):
        """Map a sparse guide centroid to this map's reachable physical layer.

        Permit one cell of XY representation error. Do not move the target to
        a different floor or across a missing/high-cost connection.
        """
        distances = self.reachable_from(position, start_cell)
        cells = np.argwhere(self.tomo.admitted & np.isfinite(distances))
        xyz = self.tomo.xyz(cells).astype(float) + [0.0, 0.0, self.cfg.body_height]
        delta = xyz - np.asarray(goal)
        valid = (np.linalg.norm(delta[:, :2], axis=1) <= self.cfg.resolution + 1e-6) & (
            abs(delta[:, 2]) <= height_tolerance
        )
        ids = np.flatnonzero(valid)
        if len(ids):
            ids = ids[np.argsort(np.linalg.norm(delta[ids], axis=1), kind="stable")]
            for i in ids:
                cell = self.native.match_body(xyz[i])
                if cell is None or not np.isfinite(distances[tuple(cell)]):
                    continue
                selected = self.tomo.xyz([cell])[0] + [0.0, 0.0, self.cfg.body_height]
                if (
                    abs(selected[2] - xyz[i, 2]) > 0.025
                    or np.linalg.norm(selected[:2] - goal[:2]) > self.cfg.resolution + 1e-6
                ):
                    continue
                return self.goal_field(selected, position[2]), selected
        raise ValueError("guide_has_no_reachable_same_layer_cell")

    def local_goal_field(self, goal, position, start_cell=None):
        """Keep reachable in-box goals. Outside goals use a reachable local exit.

        The exit is guidance within the current observation, not a claim about
        unobserved global geodesic distance.
        """
        distances = self.reachable_from(position, start_cell)
        target = self.native.match_body(goal)
        if target is not None and np.isfinite(distances[tuple(target)]):
            return self.goal_field(goal, position[2]), goal.copy(), "observed_goal"
        candidates = np.argwhere(np.isfinite(distances) & (distances >= 0.4) & (distances <= 3.0))
        if not len(candidates):
            raise ValueError("no_reachable_local_exit")
        xyz = self.tomo.xyz(candidates).astype(float)
        xyz[:, 2] += self.cfg.body_height
        remaining = np.linalg.norm(xyz - goal, axis=1)
        progress = np.linalg.norm(position - goal) - remaining
        keep = progress >= 0.1
        if not keep.any():
            raise ValueError("no_local_goal_progress")
        candidates, xyz, remaining = candidates[keep], xyz[keep], remaining[keep]
        values = distances[tuple(candidates.T)]
        rank = remaining + 0.15 * values
        local = xyz[np.argmin(rank)]
        return self.goal_field(local, position[2]), local, "local_exit"
