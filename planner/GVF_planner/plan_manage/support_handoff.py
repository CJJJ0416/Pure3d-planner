"""Check support along the start connector and at the goal."""

import numpy as np


def _match_goal_support(graph, support_xyz):
    """Resolve a physical goal surface before filtering by cost or reachability."""
    field = graph.tomo.field
    horizontal = field.goal_match_xy_m
    vertical = field.goal_match_z_m
    origin, resolution = graph.tomo.origin, graph.tomo.resolution
    xy = np.asarray(support_xyz[:2], dtype=float)
    lower = np.maximum(np.ceil((xy - horizontal - 1e-6 - origin) / resolution).astype(int), 0)
    upper = np.minimum(
        np.floor((xy + horizontal + 1e-6 - origin) / resolution).astype(int) + 1, graph.ids.shape[1:]
    )
    empty = np.empty(0, dtype=graph.ids.dtype)
    if (lower >= upper).any():
        return empty
    height = graph.tomo.ground[:, lower[0] : upper[0], lower[1] : upper[1]]
    cells = np.argwhere(np.isfinite(height) & (abs(height - support_xyz[2]) <= vertical))
    cells[:, 1:] += lower
    delta = graph.tomo.xyz(cells) - support_xyz
    dxy = np.linalg.norm(delta[:, :2], axis=1)
    choices = np.flatnonzero(dxy <= horizontal + 1e-6)
    if not len(choices):
        return empty
    # Choose the physical floor by height first, then look up its admitted nodes.
    order = np.lexsort((dxy[choices], abs(delta[choices, 2])))
    selected = choices[order[0]]
    _, x, y = cells[selected]
    return graph.nearest_column_nodes(x, y, graph.tomo.ground[tuple(cells[selected])], np.inf)


def reached_goal_support(graph, body, goal, body_height):
    """Confirm the robot is near the goal on its matched physical surface."""
    field = graph.tomo.field
    if np.linalg.norm(body[:2] - goal[:2]) > field.goal_accept_xy_m:
        return False
    offset = np.array([0.0, 0.0, body_height])
    stance = graph.match_column(body - offset, ceiling=body[2])
    if stance < 0 or abs(body[2] - (graph.xyz[stance, 2] + body_height)) > field.goal_accept_body_z_m:
        return False
    targets = _match_goal_support(graph, goal - offset)
    return bool((abs(graph.xyz[targets, 2] - graph.xyz[stance, 2]) <= field.surface_cluster_m).any())


def has_support(graph, body_xyz, body_height):
    """Require observed support and directed legal transitions along the samples."""
    support = np.asarray(body_xyz, dtype=float) - [0.0, 0.0, body_height]
    if support.ndim != 2 or support.shape[1] != 3 or not len(support) or not np.isfinite(support).all():
        return False
    origin = graph.tomo.origin - graph.tomo.resolution / 2
    cells = np.floor((support[:, :2] - origin) / graph.tomo.resolution).astype(int)
    if ((cells < 0) | (cells >= graph.ids.shape[1:])).any():
        return False
    previous = None
    for (x, y), z in zip(cells, support[:, 2]):
        nodes = graph.nearest_column_nodes(x, y, z, z + body_height)
        if previous is not None:
            outgoing = graph.neighbors[previous].ravel()
            nodes = nodes[np.isin(nodes, previous) | np.isin(nodes, outgoing)]
        if not len(nodes):
            return False
        previous = nodes
    return True
