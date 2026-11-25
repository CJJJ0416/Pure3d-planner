"""Gravity projection used by the standalone MPC map tools."""
import numpy as np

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
