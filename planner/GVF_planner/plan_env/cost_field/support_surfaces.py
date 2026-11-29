"""Find observed height clusters corroborated by adjacent XY columns."""

from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree

_TRIPLES = tuple(np.array(list(combinations(range(n), 3)), dtype=int) for n in range(9))


def _cluster_columns(cloud, columns, tolerance):
    """Keep the highest return and mean A of each separate height cluster."""
    order = np.lexsort((-cloud[:, 2], columns))
    rows, cols = cloud[order], columns[order]
    current = np.flatnonzero(np.r_[True, cols[1:] != cols[:-1]])
    end = np.r_[current[1:], len(rows)]
    peak = current.copy()
    is_peak = np.zeros(len(rows), dtype=bool)
    is_peak[current] = True
    heights = rows[:, 2]
    compare_dtype = np.result_type(heights[0], tolerance)
    # Advance every column in parallel. Compare against its cluster peak to
    # prevent a chain of small gaps from merging distinct surfaces.
    while len(current):
        current += 1
        active = current < end
        current, end, peak = current[active], end[active], peak[active]
        separate = (heights[peak] - heights[current]).astype(compare_dtype, copy=False) > tolerance
        peak[separate] = current[separate]
        is_peak[peak[separate]] = True
    starts = np.flatnonzero(is_peak)
    surfaces = rows[starts].astype(np.result_type(rows.dtype, np.float32), copy=True)
    surfaces[:, 3] = np.add.reduceat(rows[:, 3], starts) / np.diff(np.r_[starts, len(rows)])
    return surfaces, cols[starts]


def _fits_neighbor_plane(center, neighbors, resolution, field):
    """Test planes fitted to three surrounding observations, excluding the candidate."""
    if len(neighbors) < 3:
        return False
    p, q, r = neighbors[_TRIPLES[len(neighbors)]].transpose(1, 0, 2)
    u, v = q - p, r - p
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    has_area = abs(det) >= 0.25 * resolution**2
    if not has_area.any():
        return False
    p, u, v, det = p[has_area], u[has_area], v[has_area], det[has_area]
    offset = center - p
    # Barycentric coordinates in XY test coverage and interpolate the expected Z.
    alpha = (offset[:, 0] * v[:, 1] - offset[:, 1] * v[:, 0]) / det
    beta = (u[:, 0] * offset[:, 1] - u[:, 1] * offset[:, 0]) / det
    includes_center = (alpha >= -1e-6) & (beta >= -1e-6) & (alpha + beta <= 1.0 + 1e-6)
    gx = (u[:, 2] * v[:, 1] - u[:, 1] * v[:, 2]) / det
    gy = (u[:, 0] * v[:, 2] - u[:, 2] * v[:, 0]) / det
    residual = abs(offset[:, 2] - alpha * u[:, 2] - beta * v[:, 2])
    return bool(
        (
            includes_center
            & (np.hypot(gx, gy) <= field.surface_plane_max_grade)
            & (residual <= field.surface_plane_residual_m)
        ).any()
    )


def confirmed_support_surfaces(cloud, columns, shape, resolution, field):
    """Return measured candidates with flat-neighbor or local-plane evidence."""
    if not len(cloud):
        return cloud, columns
    surfaces, columns = _cluster_columns(cloud, columns, field.surface_cluster_m)
    xyz = surfaces[:, :3]
    cells = np.column_stack(np.divmod(columns, shape[1]))
    radius = field.surface_neighbor_radius_cells * resolution
    z_radius = max(
        field.surface_cluster_m, field.surface_plane_max_grade * radius + field.surface_plane_residual_m
    )
    tree = cKDTree(xyz / [radius, radius, z_radius])
    source, target = tree.query_pairs(1.0 + 1e-8, p=np.inf, output_type="ndarray").T
    displacement = xyz[target] - xyz[source]
    distance = np.linalg.norm(displacement[:, :2], axis=1)
    dz = abs(displacement[:, 2])
    adjacent = (abs(cells[target] - cells[source]).max(axis=1) == 1) & (distance <= radius + 1e-8)
    flat = adjacent & (dz <= field.surface_cluster_m)
    verified = np.zeros(len(surfaces), dtype=bool)
    left, right = source[flat], target[flat]
    rows, peers = np.r_[left, right], np.r_[right, left]
    order = np.argsort(rows, kind="stable")
    rows, peers = rows[order], peers[order]
    _, starts = np.unique(rows, return_index=True)
    # Group rows with equal neighbor counts so the usual dense ground stays vectorized.
    counts = np.diff(np.r_[starts, len(rows)])
    for count in np.unique(counts[counts >= 2]):
        indices = starts[counts == count]
        nodes = rows[indices]
        neighbors = peers[indices[:, None] + np.arange(count)]
        offsets = xyz[neighbors, :2] - xyz[nodes, None, :2]
        area = abs(
            offsets[:, :, None, 0] * offsets[:, None, :, 1] - offsets[:, :, None, 1] * offsets[:, None, :, 0]
        )
        distinct = columns[neighbors][:, :, None] != columns[neighbors][:, None, :]
        verified[nodes] = (distinct & (area >= 0.25 * resolution**2)).any(axis=(1, 2))

    near_plane = adjacent & (dz <= field.surface_plane_max_grade * distance + field.surface_plane_residual_m)
    src, dst = source[near_plane], target[near_plane]
    rows, neighbors = np.r_[src, dst], np.r_[dst, src]
    unmatched = ~verified[rows]
    rows, neighbors = rows[unmatched], neighbors[unmatched]
    # Keep the closest height candidate per neighboring column for the slope fit.
    order = np.lexsort((abs(xyz[neighbors, 2] - xyz[rows, 2]), columns[neighbors], rows))
    rows, neighbors = rows[order], neighbors[order]
    _, starts = np.unique(rows, return_index=True)
    for begin, end in zip(starts, np.r_[starts[1:], len(rows)]):
        nearby = neighbors[begin:end]
        _, first = np.unique(columns[nearby], return_index=True)
        node = rows[begin]
        verified[node] = _fits_neighbor_plane(xyz[node], xyz[nearby[first]], resolution, field)
    return surfaces[verified], columns[verified]
