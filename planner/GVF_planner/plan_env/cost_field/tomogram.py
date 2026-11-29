"""Local VST-style support slices. Indices everywhere here are (layer, x, y)."""

from dataclasses import dataclass
import pickle
from pathlib import Path

import numpy as np

from .support_surfaces import confirmed_support_surfaces
from ...config.field_settings import DEFAULT_FIELD_SETTINGS, FieldSettings

DIRECTIONS = np.array([(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy])
STOP = len(DIRECTIONS)
VST_LIMIT = 15.0


def _vst_layer_indices(ground, cost):
    """Select entire slices using VST's normalized layer simplification rule."""
    count = len(ground)
    if count <= 2:
        return list(range(count))

    # In a local Tomogram, unobserved ground is NaN and normalized A uses 1
    # as the VST barrier. Only use these replacements for the comparisons.
    ground = np.where(np.isfinite(ground), ground, -np.inf)
    cost = np.where(np.isfinite(cost), cost, 1.0)
    kept = [0]
    last = count - 2
    for layer in range(1, last):
        lower = kept[-1]
        new_support = (ground[layer] > ground[lower]) | (cost[layer] < cost[lower])
        overwritten_above = ground[layer + 1] > ground[layer]
        if np.any(new_support & overwritten_above & (cost[layer] < 1.0)):
            kept.append(layer)

    # VST always retains the penultimate slice and skips the top boundary.
    kept.append(last)
    return kept


@dataclass
class Tomogram:
    """原生 Tomogram 栅格容器（ground/cost/分辨率/原点）。"""

    cost: np.ndarray
    ground: np.ndarray
    origin: np.ndarray
    resolution: float
    prediction: bool = False
    field: FieldSettings = DEFAULT_FIELD_SETTINGS
    observed_columns: np.ndarray | None = None

    @classmethod
    def read(cls, path):
        # VST pickle inputs must come from a trusted workspace.
        """从 pickle 文件读取并解析 Tomogram。"""
        with Path(path).open("rb") as stream:
            payload = pickle.load(stream)
        data = np.asarray(payload["data"], dtype=np.float32)
        resolution = float(payload["resolution"])
        if data.ndim != 4 or data.shape[0] < 5 or not all(data.shape[1:]) or resolution <= 0:
            raise ValueError("Invalid VST Tomogram dimensions or resolution")
        origin = np.asarray(payload["center"], dtype=float) - (np.array(data.shape[2:]) // 2) * resolution
        return cls(data[0], data[3], origin, resolution)

    @classmethod
    def observed(
        cls,
        cloud,
        start,
        resolution=None,
        height_step=None,
        width=6.0,
        height=5.0,
        grid_phase=None,
        *,
        support_band=None,
        bounds=None,
        height_origin=0.0,
        confirm_surfaces=False,
        field=DEFAULT_FIELD_SETTINGS,
        simplify_layers=True,
    ):
        """Project measured XYZ as in VST: highest observed point at or below each slice.

        Carry each measured point's cost with that height, pooling only hits at nearly
        identical heights in the same column. Missing columns remain NaN.
        An explicit bounds pair uses the exact world-axis-aligned box [lower, upper).
        Slice levels are spaced by height_step relative to height_origin in world Z.
        With confirm_surfaces, each slice uses the highest cluster corroborated by adjacent columns.
        Disable simplify_layers to inspect the original slices before VST layer selection.
        """
        resolution = field.resolution_m if resolution is None else resolution
        height_step = field.slice_height_step_m if height_step is None else height_step
        cloud = np.asarray(cloud, dtype=np.float32 if bounds is None else None)
        start = np.asarray(start, dtype=float)
        if cloud.ndim != 2 or cloud.shape[1] != 4 or start.shape != (3,) or not np.isfinite(start).all():
            raise ValueError("Expected finite start XYZ and an N x 4 XYZ/trav_cost cloud")
        cloud = cloud[np.isfinite(cloud).all(axis=1) & (cloud[:, 3] >= 0) & (cloud[:, 3] <= 1)]
        if bounds is None:
            half_cells = int(np.ceil(width / (2 * resolution)))
            shape = np.full(2, 2 * half_cells + 1, dtype=int)
            phase = np.zeros(2) if grid_phase is None else np.asarray(grid_phase, dtype=float)
            if phase.shape != (2,) or not np.isfinite(phase).all():
                raise ValueError("Invalid XY grid phase")
            origin = phase + (np.rint((start[:2] - phase) / resolution) - half_cells) * resolution
            bottom, top = start[2] - height / 2, start[2] + height / 2
            cloud = cloud[(cloud[:, 2] >= bottom) & (cloud[:, 2] <= top)]
            xy = np.rint((cloud[:, :2] - origin) / resolution).astype(np.int32)
            center = np.full(2, half_cells)
        else:
            box = np.asarray(bounds, dtype=float)
            if box.shape != (2, 3) or not np.isfinite(box).all() or (box[1] <= box[0]).any():
                raise ValueError("Expected finite, ordered world XYZ box bounds")
            lower, upper = box
            extent = (upper[:2] - lower[:2]) / resolution
            shape = np.rint(extent).astype(int)
            if (shape < 1).any() or not np.allclose(extent, shape, rtol=0.0, atol=1e-6):
                raise ValueError("Box XY extents must align with the Tomogram resolution")
            origin = lower[:2] + resolution / 2
            bottom, top = lower[2], upper[2]
            cloud = cloud[((cloud[:, :3] >= lower) & (cloud[:, :3] < upper)).all(axis=1)]
            xy = np.floor((cloud[:, :2] - lower[:2]) / resolution).astype(np.int32)
            center = np.floor((start[:2] - lower[:2]) / resolution).astype(int)
        inside = np.all((xy >= 0) & (xy < shape), axis=1)
        cloud, xy = cloud[inside], xy[inside]
        column = xy[:, 0] * shape[1] + xy[:, 1]
        size = int(np.prod(shape))
        # Frontiers use evidence from the incoming cloud, before support filtering.
        observed_columns = np.bincount(column, minlength=size).reshape(shape) > 0
        if confirm_surfaces:
            cloud, column = confirmed_support_surfaces(cloud, column, shape, resolution, field)
        first_level = np.floor((bottom - height_origin) / height_step) + 1
        last_level = np.ceil((top - height_origin) / height_step)
        levels = height_origin + np.arange(first_level, last_level + 1) * height_step
        if support_band is not None and ((center >= 0) & (center < shape)).all():
            expected, tolerance = support_band
            center_returns = cloud[column == center[0] * shape[1] + center[1], 2]
            compatible = center_returns[np.abs(center_returns - expected) <= tolerance]
            if compatible.size:
                # Only refine when the ordinary slices conceal the nearest
                # height cluster at the robot. Never use cost to choose a layer.
                hit = compatible[np.argmin(abs(compatible - expected))]
                ceiling = levels[np.searchsorted(levels, hit)]
                highest = center_returns[center_returns <= ceiling].max()
                if highest - hit > field.surface_cluster_m:
                    levels = np.union1d(
                        levels, [min(float(hit) + field.surface_cluster_m, expected + tolerance)]
                    )
        ground = np.full((len(levels), size), -np.inf, dtype=np.float32)
        cost = np.full_like(ground, np.nan)
        for layer, level in enumerate(levels):
            observed = cloud[:, 2] <= level
            np.maximum.at(ground[layer], column[observed], cloud[observed, 2])
            # Pool A only from returns on the selected tread. One XY column
            # can hold other floors with unrelated traversability.
            measured = observed & (cloud[:, 2] >= ground[layer, column] - field.surface_cluster_m)
            count = np.bincount(column[measured], minlength=size)
            total = np.bincount(column[measured], weights=cloud[measured, 3], minlength=size)
            np.divide(total, count, out=cost[layer], where=count > 0)
        ground[~np.isfinite(ground)] = np.nan
        if simplify_layers:
            layers = _vst_layer_indices(ground, cost)
            ground, cost = ground[layers], cost[layers]
        return cls(
            cost.reshape(-1, *shape),
            ground.reshape(-1, *shape),
            origin,
            resolution,
            True,
            field,
            observed_columns,
        )

    @property
    def admitted(self):
        """返回当前代价门限下的可通行单元掩码。"""
        low = self.cost < self.field.support_cost_limit if self.prediction else self.cost <= VST_LIMIT
        return np.isfinite(self.ground) & np.isfinite(self.cost) & (self.cost >= 0) & low

    @property
    def feature_cost(self):
        """返回归一化到 0-1 的代价特征图。"""
        return self.cost if self.prediction else np.clip(self.cost / 50.0, 0.0, 1.0)

    def xyz(self, cells):
        """把栅格索引转换为世界坐标 XYZ。"""
        cells = np.asarray(cells, dtype=np.int32).reshape(-1, 3)
        return np.column_stack(
            (self.origin + self.resolution * cells[:, 1:], self.ground[tuple(cells.T)])
        ).astype(np.float32)

    def crop(self, center, width=6.0):
        """以给定中心裁剪局部 Tomogram 窗口。"""
        center = np.asarray(center)
        radius = int(np.floor(width / (2 * self.resolution) + 1e-6))
        lower = np.maximum(center[1:] - radius, 0)
        upper = np.minimum(center[1:] + radius + 1, self.cost.shape[1:])
        block = (slice(None), slice(lower[0], upper[0]), slice(lower[1], upper[1]))
        return (
            Tomogram(
                self.cost[block].copy(),
                self.ground[block].copy(),
                self.origin + self.resolution * lower,
                self.resolution,
                self.prediction,
                self.field,
                None if self.observed_columns is None else self.observed_columns[block[1:]].copy(),
            ),
            np.r_[0, lower],
        )

    def cloud(self):
        """导出可通行单元的世界坐标点云。"""
        cells = np.argwhere(np.isfinite(self.ground) & np.isfinite(self.cost))
        return np.column_stack((self.xyz(cells), self.feature_cost[tuple(cells.T)], cells[:, 0]))


class SupportGraph:
    """Index admitted (slice, x, y) nodes and their directed traversable edges."""

    def __init__(self, tomo, step=None):
        self.tomo = tomo
        field = tomo.field
        step = field.support_max_step_m if step is None else step
        keep = tomo.admitted
        self.cells = np.argwhere(keep).astype(np.int32)
        self.xyz = tomo.xyz(self.cells)
        self.ids = np.full(keep.shape, -1, dtype=np.int32)
        self.ids[tuple(self.cells.T)] = np.arange(len(self.cells))
        self.cost = tomo.feature_cost[tuple(self.cells.T)]
        self.neighbors = np.full((len(self.cells), STOP), -1, dtype=np.int32)
        layers, nx, ny = keep.shape
        source_layer, x, y = self.cells.T
        source_z = self.xyz[:, 2]
        layer_offsets = [offset for shift in range(1, layers) for offset in (-shift, shift)]

        # VST DecideLayer(): first strictly cheaper valid support in the same XY
        # column within the configured Z tolerance; ties follow 0, -1, +1, -2, +2, ...
        active = source_layer.copy()
        best_cost = tomo.cost[tuple(self.cells.T)].copy()
        for offset in layer_offsets:
            candidate = source_layer + offset
            layer = candidate.clip(0, layers - 1)
            values = tomo.cost[layer, x, y]
            agree = abs(tomo.ground[layer, x, y] - source_z) <= field.support_layer_switch_m + 1e-6
            better = (candidate == layer) & keep[layer, x, y] & agree & (values < best_cost)
            active[better], best_cost[better] = layer[better], values[better]

        def can_cross(layer, xp, yp, inside, diagonal):
            """判断相邻/对角栅格之间的跨层连接是否合法。"""
            target_z = tomo.ground[layer, xp, yp]
            valid = inside & keep[layer, xp, yp] & (abs(target_z - source_z) <= step + 1e-6)
            if diagonal:
                # Require both corners; enforce height compatibility along each two-edge turn.
                for ax, ay in ((xp, y), (x, yp)):
                    corner_z = tomo.ground[layer, ax, ay]
                    valid &= (
                        keep[layer, ax, ay]
                        & (abs(corner_z - source_z) <= step + 1e-6)
                        & (abs(corner_z - target_z) <= step + 1e-6)
                    )
            return valid

        for slot, (dx, dy) in enumerate(DIRECTIONS):
            tx, ty = x + dx, y + dy
            xp, yp = tx.clip(0, nx - 1), ty.clip(0, ny - 1)
            inside = (tx == xp) & (ty == yp)
            diagonal = dx != 0 and dy != 0
            valid = can_cross(active, xp, yp, inside, diagonal)
            self.neighbors[valid, slot] = self.ids[active[valid], xp[valid], yp[valid]]

            # An observed ground hit can be repeated in several VST slices with
            # identical cost. Try another representation when the active one has
            # no valid successor in this direction. The departure height must agree.
            if not tomo.prediction:
                continue
            for offset in layer_offsets:
                alternative = active + offset
                layer = alternative.clip(0, layers - 1)
                same = keep[layer, x, y] & (
                    abs(tomo.ground[layer, x, y] - source_z) <= field.surface_cluster_m
                )
                use = (
                    (alternative == layer)
                    & same
                    & (self.neighbors[:, slot] < 0)
                    & can_cross(layer, xp, yp, inside, diagonal)
                )
                self.neighbors[use, slot] = self.ids[layer[use], xp[use], yp[use]]

    def lookup(self, cells):
        """按栅格索引查询 ground/cost 值。"""
        cells = np.asarray(cells, dtype=np.int32).reshape(-1, 3)
        valid = np.all((cells >= 0) & (cells < self.ids.shape), axis=1)
        result = np.full(len(cells), -1, dtype=np.int32)
        result[valid] = self.ids[tuple(cells[valid].T)]
        return result

    def match(self, xyz, horizontal=None, vertical=None):
        """把任意 XYZ 匹配到最近的合法支撑单元。"""
        horizontal = self.tomo.field.goal_match_xy_m if horizontal is None else horizontal
        vertical = self.tomo.field.goal_match_z_m if vertical is None else vertical
        delta = np.abs(self.xyz - xyz)
        distance = np.linalg.norm(delta[:, :2], axis=1)
        choices = np.flatnonzero((distance <= horizontal + 1e-6) & (delta[:, 2] <= vertical))
        if len(choices) == 0:
            return -1
        order = np.lexsort((self.cost[choices], distance[choices], delta[choices, 2]))
        return int(choices[order[0]])

    def nearest_column_nodes(self, x, y, z, ceiling):
        """Select the closest observed surface below the body, then apply admission."""
        heights = self.tomo.ground[:, x, y]
        observed = np.isfinite(heights) & (heights <= ceiling)
        if not observed.any():
            return np.empty(0, dtype=self.ids.dtype)
        layer = np.where(observed, np.abs(heights - z), np.inf).argmin()
        ids = self.ids[:, x, y]
        # A costly closest surface must not snap through to a different floor.
        if ids[layer] < 0:
            return np.empty(0, dtype=self.ids.dtype)
        # The same surface can appear with slightly different maxima in adjacent slices.
        same_surface = observed & (abs(heights - heights[layer]) <= self.tomo.field.surface_cluster_m)
        return ids[(ids >= 0) & same_surface]

    def match_column(self, xyz, *, ceiling=np.inf):
        """Match the nearest observed layer of the current XY column."""
        xyz = np.asarray(xyz, dtype=float)
        if not np.isfinite(xyz).all():
            return -1
        lower = self.tomo.origin - self.tomo.resolution / 2
        xy = np.floor((xyz[:2] - lower) / self.tomo.resolution).astype(int)
        if np.any(xy < 0) or np.any(xy >= self.ids.shape[1:]):
            return -1
        choices = self.nearest_column_nodes(*xy, xyz[2], ceiling)
        if not len(choices):
            return -1
        return int(choices[self.cost[choices].argmin()])
