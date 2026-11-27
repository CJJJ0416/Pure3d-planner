"""Rank short, directed support paths with and without the C field."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from ..plan_env.cost_field.goal_value import GoalField
from ..plan_env.cost_field.tomogram import DIRECTIONS, SupportGraph


@dataclass(frozen=True)
class LocalPath:
    """一条局部候选路径及其端点、长度与风险摘要。"""

    nodes: tuple[int, ...]
    length_m: float
    remaining_value: float
    min_risk_distance_m: float
    clearance_penalty: float
    direction_penalty: float
    risk_score: float
    turn_rad: float = 0.0


@dataclass(frozen=True)
class LocalPathRanking:
    """多条局部路径的排序结果与最优路径。"""

    risk_direction: np.ndarray
    combined_direction: np.ndarray
    goal_only: tuple[LocalPath, ...]
    with_risk: tuple[LocalPath, ...]


def _edge_fields(graph, goal, distance, clearance_m):
    """Derive risk-guided directions and soft costs for the same legal edge set."""
    field = graph.tomo.field
    legal = graph.neighbors >= 0
    neighbors = np.maximum(graph.neighbors, 0)  # Placeholder index for slots masked by legal.
    offset = np.asarray(graph.xyz, dtype=float)[neighbors] - graph.xyz[:, None]
    length = np.linalg.norm(offset, axis=2)
    unit = np.divide(offset, length[..., None], out=np.zeros_like(offset), where=legal[..., None])
    slope = np.divide(
        distance[neighbors] - distance[:, None], length, out=np.full_like(length, -np.inf), where=legal
    )

    nodes = np.arange(len(graph.xyz))
    slot = slope.argmax(axis=1)
    best = slope[nodes, slot]
    away = np.where((best > 1e-6)[:, None], unit[nodes, slot], 0.0)
    deficit = np.maximum(0.0, (clearance_m - distance) / clearance_m)
    strength = np.clip(best, 0.0, 1.0) * np.minimum(deficit, 1.0)
    combined = goal.direction + field.risk_direction_gain * strength[:, None] * away
    norm = np.linalg.norm(combined, axis=1, keepdims=True)
    combined = np.divide(
        combined, norm, out=np.zeros_like(combined), where=(norm > 1e-9) & np.isfinite(goal.value[:, None])
    )

    proximity = 0.5 * (deficit[:, None] + deficit[neighbors])
    alignment = np.clip(np.einsum("nkd,nd->nk", unit, combined), -1.0, 1.0)
    direction_penalty = field.risk_direction_penalty_weight * strength[:, None] * (1.0 - alignment)
    return legal, neighbors, length, away, combined, proximity, direction_penalty


def _straight_tail(cells, start, first, end, neighbors, usable):
    offset = cells[end] - cells[first]
    steps = int(np.abs(offset).max())
    if not steps:
        return (start, first) if first == end else None
    path = [start, int(first)]
    current = first
    previous = cells[first]
    for index in range(1, steps + 1):
        target = cells[first] + np.rint(offset * index / steps).astype(int)
        slot = ((target - previous == DIRECTIONS).all(axis=1)).argmax()
        if not usable[current, slot]:
            return None
        current = neighbors[current, slot]
        if current == start:
            return None
        path.append(int(current))
        previous = target
    return tuple(path) if current == end else None


def _path_edges(neighbors, nodes):
    source = np.asarray(nodes[:-1])
    slot = (neighbors[source] == np.asarray(nodes[1:])[:, None]).argmax(axis=1)
    return source, slot


def _heading_change(graph, nodes):
    steps = np.diff(graph.cells[list(nodes), 1:], axis=0)
    heading = np.unwrap(np.arctan2(steps[:, 1], steps[:, 0]))
    return float(np.abs(np.diff(heading)).sum())


def _candidates(graph, goal, start, horizon_m, legal, neighbors, length):
    # Allow 0.1 mm at the horizon for near-planar raster steps measured in XYZ.
    tolerance = 1e-4
    reachable = np.isfinite(goal.value)
    # Terminate at the goal and disallow returning to the start after the first edge.
    usable = legal & (goal.successor[:, None] >= 0) & reachable[:, None] & reachable[neighbors]
    first_slots = np.flatnonzero(usable[start] & (length[start] <= horizon_m + tolerance))
    if not len(first_slots):
        return

    source, slot = np.nonzero(usable & (neighbors != start))
    count = len(graph.xyz)
    forward = csr_matrix((length[source, slot], (source, neighbors[source, slot])), shape=(count, count))
    first_nodes = neighbors[start, first_slots]
    tails, predecessors = dijkstra(
        forward, directed=True, indices=first_nodes, limit=horizon_m + tolerance, return_predecessors=True
    )
    total = tails + length[start, first_slots, None]
    eligible = (total <= horizon_m + tolerance) & (goal.value < goal.value[start] - 1e-9)
    # Compare paths with substantial lookahead. A goal inside the window may end earlier.
    longest = total[eligible].max(initial=0.0)
    eligible &= (total >= 0.8 * longest - tolerance) | (goal.successor < 0)
    cells = graph.cells[:, 1:]
    for tree, end in zip(*np.nonzero(eligible)):
        path = [int(end)]
        while path[-1] != first_nodes[tree]:
            path.append(int(predecessors[tree, path[-1]]))
        nodes = (start, *reversed(path))
        arc = float(total[tree, end])
        turn = _heading_change(graph, nodes)
        straight = _straight_tail(cells, start, first_nodes[tree], end, neighbors, usable)
        if straight is not None and straight != nodes:
            straight_arc = float(length[_path_edges(neighbors, straight)].sum())
            straight_turn = _heading_change(graph, straight)
            # Use geometric smoothing only for routes of comparable length.
            if (
                straight_arc <= min(horizon_m + tolerance, arc + 0.1 * graph.tomo.resolution)
                and straight_turn + 1e-9 < turn
            ):
                nodes, arc, turn = straight, straight_arc, straight_turn
        yield nodes, arc, turn


def _checked_distance(graph, goal, signed_distance, start_node, horizon_m, clearance_m, risk_weight):
    count = len(graph.xyz)
    distance = np.asarray(signed_distance, dtype=float)
    if not isinstance(start_node, (int, np.integer)) or not 0 <= start_node < count:
        raise ValueError("Expected a valid start support node")
    if distance.shape != (count,) or not np.isfinite(distance).all():
        raise ValueError("Expected one finite signed distance per support node")
    if goal.value.shape != (count,) or goal.direction.shape != (count, 3):
        raise ValueError("Goal field does not match the support graph")
    if (
        not np.isfinite([horizon_m, clearance_m, risk_weight]).all()
        or horizon_m <= 0.0
        or clearance_m <= 0.0
        or risk_weight < 0.0
    ):
        raise ValueError("Expected a positive horizon and clearance and a nonnegative risk weight")
    return distance


def _score_path(
    graph, goal, distance, risk_weight, length, proximity, direction, nodes, arc, turn, turn_weight=0.0
):
    source, slot = _path_edges(graph.neighbors, nodes)
    edges = length[source, slot]
    clearance_penalty = float(edges @ proximity[source, slot])
    direction_penalty = float(edges @ direction[source, slot])
    remaining = float(goal.value[nodes[-1]])
    score = remaining + turn_weight * turn + risk_weight * (clearance_penalty + direction_penalty)
    return LocalPath(
        nodes,
        arc,
        remaining,
        float(distance[list(nodes)].min()),
        clearance_penalty,
        direction_penalty,
        score,
        turn,
    )


def _rank(away, combined, paths, *, turn_weight=0.0):
    goal_only = tuple(
        sorted(
            paths,
            key=lambda path: (
                path.remaining_value + turn_weight * path.turn_rad,
                path.turn_rad,
                path.length_m,
                path.nodes,
            ),
        )
    )
    with_risk = tuple(sorted(goal_only, key=lambda path: path.risk_score))
    return LocalPathRanking(away, combined, goal_only, with_risk)


def rank_local_paths(
    graph: SupportGraph,
    goal: GoalField,
    signed_distance,
    start_node: int,
    *,
    horizon_m: float | None = None,
    clearance_m: float | None = None,
    risk_weight: float | None = None,
) -> LocalPathRanking:
    """Evaluate the same A/goal-only candidates with and without C penalties.

    A separate forward tree for each legal first edge keeps different initial
    directions and routes to the same endpoint. A straighter raster route is
    preferred if it follows legal edges and fits the same horizon. The base
    score is remaining goal value, with heading change used for ties. The C
    score adds integrated clearance deficit and a directional penalty.
    """
    field = graph.tomo.field
    horizon_m = field.path_horizon_m if horizon_m is None else horizon_m
    clearance_m = field.risk_clearance_m if clearance_m is None else clearance_m
    risk_weight = field.risk_path_weight if risk_weight is None else risk_weight
    distance = _checked_distance(
        graph, goal, signed_distance, start_node, horizon_m, clearance_m, risk_weight
    )

    legal, neighbors, length, away, combined, proximity, direction = _edge_fields(
        graph, goal, distance, clearance_m
    )
    paths = (
        _score_path(graph, goal, distance, risk_weight, length, proximity, direction, nodes, arc, turn)
        for nodes, arc, turn in _candidates(graph, goal, int(start_node), horizon_m, legal, neighbors, length)
    )
    return _rank(away, combined if risk_weight > 0.0 else goal.direction, paths)
