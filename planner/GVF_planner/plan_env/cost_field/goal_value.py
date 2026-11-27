"""Goal value and direction on the observed, directed support graph."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, dijkstra

from .tomogram import SupportGraph


@dataclass(frozen=True)
class GoalField:
    """Remaining value and next directed support edge for each graph node."""

    goal_node: int
    value: np.ndarray
    successor: np.ndarray
    direction: np.ndarray
    kind: str = "support_goal"
    exit_nodes: tuple[int, ...] = ()
    reference_z: float | None = None


def match_goal_support(graph, support_xyz, *, horizontal=None, vertical=None):
    """Resolve a physical goal surface before filtering by cost or reachability."""
    field = graph.tomo.field
    horizontal = field.goal_match_xy_m if horizontal is None else horizontal
    vertical = field.goal_match_z_m if vertical is None else vertical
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


def _height_channel_terminals(graph, start, reached, source, target, z_error):
    """Find reachable supports beyond two same-direction steps on a legal channel."""
    field = graph.tomo.field
    improved = z_error[start] - z_error >= field.goal_channel_min_gain_m
    if not field.goal_terminal_height_weight or not improved[reached].any():
        return np.empty(0, dtype=np.int32)
    count = len(graph.xyz)
    reachable = np.zeros(count, dtype=bool)
    reachable[reached] = True
    gain = z_error[source] - z_error[target]
    rising = reachable[source] & (gain >= field.goal_channel_step_m)
    if not rising.any():
        return np.empty(0, dtype=np.int32)
    continuing = reachable[source] & (gain >= -field.goal_channel_step_m)
    channel_source = source[continuing]
    channel_target = target[continuing]

    def from_steps(steps):
        # A temporary source starts traversal just past each qualifying step.
        """由目标层步骤构造多目标值场。"""
        destinations = np.unique(target[steps])
        rows = np.r_[channel_source, np.full(len(destinations), count)]
        cols = np.r_[channel_target, destinations]
        channel = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(count + 1, count + 1))
        return breadth_first_order(channel, count, directed=True, return_predecessors=False)[1:]

    after_first = np.zeros(count, dtype=bool)
    after_first[from_steps(rising)] = True
    after_second = from_steps(rising & after_first[source])
    return after_second[improved[after_second]]


def _unknown_frontier(tomo):
    observed = tomo.observed_columns
    if observed is None:
        observed = np.isfinite(tomo.ground).any(axis=0)
    labels, _ = label(~observed)
    size = np.bincount(labels.ravel())
    unknown = (labels > 0) & (size[labels] >= tomo.field.frontier_min_unknown_cells)
    # A frontier is an observed side of a four-connected unknown region.
    boundary = np.zeros_like(unknown)
    boundary[1:] |= unknown[:-1]
    boundary[:-1] |= unknown[1:]
    boundary[:, 1:] |= unknown[:, :-1]
    boundary[:, :-1] |= unknown[:, 1:]
    return boundary


def build_goal_field(
    graph: SupportGraph,
    goal_body_xyz,
    *,
    body_height: float,
    horizontal: float | None = None,
    vertical: float | None = None,
    cost_weight: float | None = None,
    bounds=None,
    start_node: int | None = None,
    node_cost=None,
    allow_frontier: bool = True,
) -> GoalField:
    """Match the goal in XYZ and propagate value using horizontal edge cost."""
    field = graph.tomo.field
    horizontal = field.goal_match_xy_m if horizontal is None else horizontal
    vertical = field.goal_match_z_m if vertical is None else vertical
    cost_weight = field.goal_cost_weight if cost_weight is None else cost_weight
    goal = np.asarray(goal_body_xyz, dtype=float)
    parameters = np.array([body_height, horizontal, vertical, cost_weight])
    if goal.shape != (3,) or not np.isfinite(goal).all():
        raise ValueError("Expected a finite body goal XYZ")
    if not np.isfinite(parameters).all() or (parameters < 0).any():
        raise ValueError("Expected finite, nonnegative goal-field parameters")

    support_goal = goal - [0.0, 0.0, body_height]
    count = len(graph.xyz)
    direction = np.zeros((count, 3), dtype=float)
    successor = np.full(count, -1, dtype=np.int32)

    def unavailable(kind):
        """构造不可用/无解的目标场占位结果。"""
        return GoalField(
            -1, np.full(count, np.inf), successor, direction, kind, reference_z=float(support_goal[2])
        )

    outside = False
    if bounds is not None:
        box = np.asarray(bounds, dtype=float)
        if box.shape != (2, 3) or not np.isfinite(box).all() or (box[1] <= box[0]).any():
            raise ValueError("Expected finite, ordered world XYZ box bounds")
        outside = bool(((goal < box[0]) | (goal >= box[1])).any())
    if (outside and start_node is None) or (start_node is not None and start_node < 0):
        return unavailable("unmatched_start")
    if start_node is not None and start_node >= count:
        raise ValueError("Start node is outside the support graph")

    goals = (
        np.empty(0, dtype=np.int32)
        if outside
        else match_goal_support(graph, support_goal, horizontal=horizontal, vertical=vertical)
    )
    no_goal = "unreachable_goal_support" if len(goals) else "unmatched_goal"
    if not len(goals) and (not allow_frontier or bounds is None or start_node is None):
        return unavailable(no_goal)

    source, slot = np.nonzero(graph.neighbors >= 0)
    target = graph.neighbors[source, slot]
    length_xy = np.linalg.norm(graph.xyz[target, :2] - graph.xyz[source, :2], axis=1)
    cost = graph.cost if node_cost is None else np.asarray(node_cost, dtype=float)
    if cost.shape != (count,) or not np.isfinite(cost).all() or (cost < 0.0).any():
        raise ValueError("Expected a finite, nonnegative score per support node")
    weights = length_xy * (1.0 + cost_weight * 0.5 * (cost[source] + cost[target]))
    if start_node is not None:
        forward = csr_matrix((weights, (source, target)), shape=(count, count))
        reached = breadth_first_order(forward, start_node, directed=True, return_predecessors=False)
        candidates = goals[np.isin(goals, reached)]
    else:
        candidates = goals

    exits = ()
    if len(candidates):
        order = np.lexsort((graph.cost[candidates], abs(graph.xyz[candidates, 2] - support_goal[2])))
        anchor = int(candidates[order[0]])
        reference_z = float(graph.xyz[anchor, 2])
        # Reverse the directed support edges so value propagates from the goal.
        reverse = csr_matrix((weights, (target, source)), shape=(count, count))
        value, predecessor, _ = dijkstra(
            reverse, directed=True, indices=goals, min_only=True, return_predecessors=True
        )
        kind = "support_goal"
    else:
        if not allow_frontier or bounds is None:
            return unavailable(no_goal)
        x, y = graph.cells[:, 1:].T
        nx, ny = graph.ids.shape[1:]
        terminal_mask = (
            ((x == 0) | (x == nx - 1) | (y == 0) | (y == ny - 1))
            if outside
            else (_unknown_frontier(graph.tomo)[x, y])
        )
        frontiers = reached[terminal_mask[reached] & (reached != start_node)]
        height_error = abs(graph.xyz[:, 2] - support_goal[2])
        channels = _height_channel_terminals(graph, start_node, reached, source, target, height_error)
        terminals = np.union1d(frontiers, channels)
        if not len(terminals):
            return unavailable("no_reachable_exit" if outside else "no_reachable_frontier")
        residual = np.linalg.norm(graph.xyz[terminals, :2] - support_goal[:2], axis=1)
        residual += field.goal_terminal_height_weight * height_error[terminals]
        # One virtual goal lets Dijkstra compare all terminals plus their residuals.
        reverse = csr_matrix(
            (
                np.r_[weights, residual],
                (np.r_[target, np.full(len(terminals), count)], np.r_[source, terminals]),
            ),
            shape=(count + 1, count + 1),
        )
        value, predecessor = dijkstra(reverse, directed=True, indices=count, return_predecessors=True)
        value, predecessor = value[:count], predecessor[:count]
        anchor = start_node
        while 0 <= predecessor[anchor] < count:
            anchor = int(predecessor[anchor])
        kind = (
            "height_channel"
            if anchor in channels and not terminal_mask[anchor]
            else "box_exit" if outside else "frontier"
        )
        reference_z = float(support_goal[2])
        exits = tuple(map(int, terminals))

    moving = (predecessor >= 0) & (predecessor < count)
    successor[moving] = predecessor[moving]
    offsets = graph.xyz[successor[moving]] - graph.xyz[moving]
    direction[moving] = offsets / np.linalg.norm(offsets, axis=1, keepdims=True)
    return GoalField(anchor, value, successor, direction, kind, exits, reference_z)


def select_goal_field(graph, targets, *, start_node, accept=None, **options):
    """Prefer reachable physical targets in route order, then reachable frontiers."""
    targets = tuple(targets)
    exact_first = len(targets) > 1
    failure = "no_reachable_target"
    unresolved = []

    def can_use(goal):
        """判断目标场能否从给定起点使用。"""
        return goal.goal_node >= 0 and goal.successor[start_node] >= 0 and (accept is None or accept(goal))

    # A single manual target can use the fallback in the same solve. With
    # multiple route samples, try all physical targets before any fallback.
    for target in targets:
        goal = build_goal_field(
            graph, target, start_node=start_node, allow_frontier=not exact_first, **options
        )
        if can_use(goal):
            return goal, target, None
        if goal.goal_node < 0:
            if exact_first:
                unresolved.append(target)
            else:
                failure = goal.kind

    for target in unresolved:
        goal = build_goal_field(graph, target, start_node=start_node, **options)
        if can_use(goal):
            return goal, target, None
        if goal.goal_node < 0:
            failure = goal.kind
    return None, None, failure
