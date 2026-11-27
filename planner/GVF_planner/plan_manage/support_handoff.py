"""Check support along the start connector and at the goal."""

import numpy as np

from ..plan_env.cost_field.goal_value import match_goal_support


def reached_goal_support(graph, body, goal, body_height):
    """Confirm the robot is near the goal on its matched physical surface."""
    field = graph.tomo.field
    if np.linalg.norm(body[:2] - goal[:2]) > field.goal_accept_xy_m:
        return False
    offset = np.array([0.0, 0.0, body_height])
    stance = graph.match_column(body - offset, ceiling=body[2])
    if stance < 0 or abs(body[2] - (graph.xyz[stance, 2] + body_height)) > field.goal_accept_body_z_m:
        return False
    targets = match_goal_support(graph, goal - offset)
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
