"""Goal value and direction on the observed, directed support graph."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, dijkstra

from .tomogram import SupportGraph


@dataclass(frozen=True)
class GoalField:
    """Remaining travel cost and next directed edge toward the selected support."""

    goal_node: int
    value: np.ndarray
    successor: np.ndarray
    direction: np.ndarray
    kind: str


def build_goal_field(
    graph: SupportGraph,
    goal_body_xyz,
    *,
    body_height: float,
    start_node: int,
    node_cost=None,
) -> GoalField:
    """Choose a reachable support by XYZ error, then propagate travel cost to it."""
    field = graph.tomo.field
    goal = np.asarray(goal_body_xyz, dtype=float)
    if goal.shape != (3,) or not np.isfinite(goal).all():
        raise ValueError("Expected a finite body goal XYZ")
    if not np.isfinite(body_height) or body_height < 0:
        raise ValueError("Expected a finite, nonnegative body height")

    count = len(graph.xyz)
    successor = np.full(count, -1, dtype=np.int32)
    direction = np.zeros((count, 3), dtype=float)
    if start_node < 0:
        return GoalField(-1, np.full(count, np.inf), successor, direction, "unmatched_start")
    if start_node >= count:
        raise ValueError("Start node is outside the support graph")

    cost = graph.cost if node_cost is None else np.asarray(node_cost, dtype=float)
    if cost.shape != (count,) or not np.isfinite(cost).all() or (cost < 0).any():
        raise ValueError("Expected a finite, nonnegative score per support node")
    source, slot = np.nonzero(graph.neighbors >= 0)
    target = graph.neighbors[source, slot]
    length = np.linalg.norm(graph.xyz[target, :2] - graph.xyz[source, :2], axis=1)
    weights = length * (1.0 + field.goal_cost_weight * 0.5 * (cost[source] + cost[target]))
    forward = csr_matrix((weights, (source, target)), shape=(count, count))
    reached = breadth_first_order(forward, start_node, directed=True, return_predecessors=False)

    # The current graph already reflects the observation mask. Score every
    # reachable support against the original goal, regardless of box membership.
    support_goal = goal - [0.0, 0.0, body_height]
    delta = graph.xyz[reached] - support_goal
    error = np.linalg.norm(delta[:, :2], axis=1) + field.goal_terminal_height_weight * np.abs(delta[:, 2])
    best = int(error.argmin())
    # Prefer the current support if a different terminal offers no XYZ progress.
    anchor = int(reached[best]) if error[best] < error[0] - 1e-9 else start_node

    # Select the terminal before pricing the trip so necessary detours can win.
    value, predecessor = dijkstra(forward.T.tocsr(), directed=True, indices=anchor, return_predecessors=True)
    moving = predecessor >= 0
    successor[moving] = predecessor[moving]
    offsets = graph.xyz[successor[moving]] - graph.xyz[moving]
    direction[moving] = offsets / np.linalg.norm(offsets, axis=1, keepdims=True)
    return GoalField(anchor, value, successor, direction, "reachable_support")


def select_goal_field(graph, targets, *, start_node, accept=None, **options):
    """Return the first forward target with usable motion in route order."""
    if start_node < 0:
        return None, None, "unmatched_start"

    failure = None
    for target in targets:
        goal = build_goal_field(graph, target, start_node=start_node, **options)
        moving = goal.successor[start_node] >= 0
        if moving and (accept is None or accept(goal)):
            return goal, target, None
        if moving:
            failure = "no_reachable_target"
        elif failure is None:
            failure = "no_goal_progress"
    return None, None, failure or "no_reachable_target"
