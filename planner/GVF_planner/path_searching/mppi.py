"""Sample GVF-guided paths along directed edges of the local support graph."""

from dataclasses import dataclass

import numpy as np

from ..plan_env.cost_field.goal_value import GoalField
from ..plan_env.cost_field.tomogram import DIRECTIONS, SupportGraph
from .local_paths import (
    LocalPathRanking,
    _checked_distance,
    _edge_fields,
    _heading_change,
    _rank,
    _score_path,
)


@dataclass(frozen=True)
class MppiRound:
    """Unused nodes are -1. Rollouts without goal progress have infinite scores."""

    nodes: np.ndarray
    scores: np.ndarray
    weights: np.ndarray


@dataclass(frozen=True)
class MppiResult:
    """MPPI 输出：路径排序、控制序列与可视化调试信息。"""

    ranking: LocalPathRanking
    rounds: tuple[MppiRound, ...]
    nominal_offsets_rad: np.ndarray
    nominal_path: tuple[int, ...]


_EDGE_HEADING = np.arctan2(DIRECTIONS[:, 1], DIRECTIONS[:, 0])
_HORIZON_TOLERANCE_M = 1e-4


def _rollout(start, goal, heading, offsets, usable, neighbors, length, edge_penalty, horizon, turn_weight):
    """Project each sampled heading onto one legal, unvisited support edge."""
    samples, steps = offsets.shape
    row = np.arange(samples)
    nodes = np.full((samples, steps + 1), -1, dtype=np.int32)
    nodes[:, 0] = start
    current = nodes[:, 0].copy()
    active = np.ones(samples, dtype=bool)
    arc = np.zeros(samples)
    penalty = np.zeros(samples)
    previous_heading = np.zeros(samples)

    for step in range(steps):
        targets = neighbors[current]
        lengths = length[current]
        available = usable[current] & (lengths <= (horizon - arc)[:, None])
        visited = (targets[:, :, None] == nodes[:, None, : step + 1]).any(axis=2)
        available &= ~visited
        active &= available.any(axis=1)
        if not active.any():
            break

        # Each rollout can diverge, so look up the field at its own current node.
        yaw = heading[current] + offsets[:, step]
        alignment = np.cos(_EDGE_HEADING - yaw[:, None])
        slot = np.where(available, alignment, -np.inf).argmax(axis=1)
        source = current[active]
        selected = slot[active]
        current[active] = targets[row[active], selected]
        nodes[active, step + 1] = current[active]
        arc[active] += length[source, selected]
        penalty[active] += edge_penalty[source, selected]
        chosen_heading = _EDGE_HEADING[selected]
        if step:
            turn = (chosen_heading - previous_heading[active] + np.pi) % (2 * np.pi) - np.pi
            penalty[active] += turn_weight * np.abs(turn)
        previous_heading[active] = chosen_heading

    remaining = goal.value[current]
    progresses = remaining < goal.value[start] - 1e-9
    return nodes, np.where(progresses, remaining + penalty, np.inf), arc


def sample_mppi_paths(
    graph: SupportGraph,
    goal: GoalField,
    signed_distance,
    start_node: int,
    *,
    horizon_m: float | None = None,
    clearance_m: float | None = None,
    risk_weight: float | None = None,
    turn_weight: float | None = None,
    samples: int = 512,
    rounds: int = 2,
    noise_rad: float = 0.55,
    temperature: float = 0.25,
    seed: int | np.random.Generator = 0,
) -> MppiResult:
    """Perturb per-edge heading offsets from the local GVF, then reweight them.

    Each rollout projects the commanded heading onto the best-aligned legal
    edge. The support graph fixes XYZ and reachability. Terminal goal value,
    cumulative heading change and integrated C penalties give the objective.
    Both rankings use the same pool. Set risk_weight to zero to sample using
    only the goal direction and turn cost.
    """
    field = graph.tomo.field
    horizon_m = field.path_horizon_m if horizon_m is None else horizon_m
    clearance_m = field.risk_clearance_m if clearance_m is None else clearance_m
    risk_weight = field.risk_path_weight if risk_weight is None else risk_weight
    turn_weight = field.path_turn_weight if turn_weight is None else turn_weight
    distance = _checked_distance(
        graph, goal, signed_distance, start_node, horizon_m, clearance_m, risk_weight
    )
    if (
        not isinstance(samples, (int, np.integer))
        or samples < 2
        or not isinstance(rounds, (int, np.integer))
        or rounds < 1
    ):
        raise ValueError("Expected at least two samples per round and one round")
    if not np.isfinite([noise_rad, temperature]).all() or min(noise_rad, temperature) <= 0.0:
        raise ValueError("Expected positive heading noise and temperature")
    if not np.isfinite(turn_weight) or turn_weight < 0.0:
        raise ValueError("Expected a finite, nonnegative turn weight")

    legal, neighbors, length, away, combined, proximity, direction = _edge_fields(
        graph, goal, distance, clearance_m
    )
    guide = combined if risk_weight > 0.0 else goal.direction
    reachable = np.isfinite(goal.value)
    usable = legal & reachable[neighbors] & reachable[:, None] & (goal.successor[:, None] >= 0)
    horizon = horizon_m + _HORIZON_TOLERANCE_M
    if not (usable[start_node] & (length[start_node] <= horizon)).any():
        return MppiResult(_rank(away, guide, ()), (), np.empty(0), ())

    steps = min(len(graph.xyz) - 1, int(horizon / length[usable].min()))
    rng = np.random.default_rng(seed)
    nominal = np.zeros(steps)
    heading = np.arctan2(guide[:, 1], guide[:, 0])
    edge_penalty = risk_weight * length * (proximity + direction)
    candidates = {}
    batches = []
    for _ in range(rounds):
        noise = rng.normal(0.0, noise_rad, (samples, steps))
        noise[0] = 0.0
        nodes, scores, arc = _rollout(
            start_node,
            goal,
            heading,
            nominal + noise,
            usable,
            neighbors,
            length,
            edge_penalty,
            horizon,
            turn_weight,
        )
        eligible = np.isfinite(scores)
        weights = np.zeros(samples)
        if eligible.any():
            valid_scores = scores[eligible]
            weights[eligible] = np.exp(-(valid_scores - valid_scores.min()) / temperature)
            weights /= weights.sum()
            # Finished rollouts have no control contribution at later steps.
            active_weight = weights[:, None] * (nodes[:, 1:] >= 0)
            weight_sum = active_weight.sum(axis=0)
            nominal += np.divide(
                (active_weight * noise).sum(axis=0), weight_sum, out=np.zeros(steps), where=weight_sum > 0.0
            )
        for path, arc_m in zip(nodes[eligible], arc[eligible]):
            candidates[tuple(map(int, path[path >= 0]))] = float(arc_m)
        batches.append(MppiRound(nodes, scores, weights))

    # Project the final weighted controls through the graph before ranking them.
    nodes, scores, arc = _rollout(
        start_node,
        goal,
        heading,
        nominal[None, :],
        usable,
        neighbors,
        length,
        edge_penalty,
        horizon,
        turn_weight,
    )
    nominal_path = ()
    if np.isfinite(scores[0]):
        nominal_path = tuple(map(int, nodes[0, nodes[0] >= 0]))
        candidates[nominal_path] = float(arc[0])
    paths = (
        _score_path(
            graph,
            goal,
            distance,
            risk_weight,
            length,
            proximity,
            direction,
            nodes,
            arc,
            _heading_change(graph, nodes),
            turn_weight,
        )
        for nodes, arc in candidates.items()
    )
    return MppiResult(
        _rank(away, guide, paths, turn_weight=turn_weight), tuple(batches), nominal, nominal_path
    )
