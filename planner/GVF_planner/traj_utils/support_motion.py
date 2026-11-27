"""Integrate body-frame commands and check them against the support graph."""

import numpy as np

from ..plan_env.cost_field.tomogram import DIRECTIONS

_SLOTS = np.full((3, 3), -1, dtype=int)
_SLOTS[tuple((DIRECTIONS + 1).T)] = np.arange(len(DIRECTIONS))


def match_body(graph, body, body_height):
    """Match the current column near the stance, excluding distant lower floors."""
    body = np.asarray(body, dtype=float)
    start = graph.match_column(body - [0.0, 0.0, body_height], ceiling=body[2])
    if start >= 0 and body[2] - graph.xyz[start, 2] > 2 * body_height:
        return -1
    return start


def step_on_support(graph, xy, yaw, nodes, command, duration, valid, risk=None):
    """Integrate a constant body twist, updating the batch validity mask in place."""
    # Use the kinematic trajectory, with at most one quarter-cell per check.
    origin = graph.tomo.origin - graph.tomo.resolution / 2
    speed = np.linalg.norm(command[:, :2], axis=1)
    parts = max(1, int(np.ceil(speed.max() * duration / (0.25 * graph.tomo.resolution))))
    dt = duration / parts
    vx, vy = command[:, :2].T
    turn = command[:, 2] * dt
    # Integrate the body twist over each substep using its midpoint heading.
    scale = dt * np.sinc(turn / (2 * np.pi))
    penalty = np.zeros(len(nodes))
    for _ in range(parts):
        mid = yaw + turn / 2
        c, s = np.cos(mid), np.sin(mid)
        xy = xy + scale[:, None] * np.column_stack((c * vx - s * vy, s * vx + c * vy))
        yaw = yaw + turn
        cells = np.floor((xy - origin) / graph.tomo.resolution).astype(int)
        delta = cells - graph.cells[nodes, 1:]
        # Clip for indexing only. The mask rejects jumps past adjacent cells.
        indices = np.clip(delta + 1, 0, 2)
        slot = _SLOTS[tuple(indices.T)]
        stay = (delta == 0).all(axis=1)
        target = np.where(stay, nodes, graph.neighbors[nodes, np.maximum(slot, 0)])
        valid &= (abs(delta) <= 1).all(axis=1) & (target >= 0)
        next_nodes = np.where(valid, target, nodes)
        if risk is not None:
            penalty += 0.5 * (risk[nodes] + risk[next_nodes]) * speed * dt
        nodes = next_nodes
    return xy, yaw, nodes, penalty


def command_has_support(graph, body, yaw, body_height, command, duration):
    """Check a command lease using the current measured pose and latest graph."""
    body = np.asarray(body, dtype=float)
    command = np.asarray(command, dtype=float)
    if (
        body.shape != (3,)
        or command.shape != (3,)
        or not np.isfinite([*body, *command, yaw, body_height, duration]).all()
        or min(duration, body_height) <= 0.0
    ):
        return False
    start = match_body(graph, body, body_height)
    return start >= 0 and command_stays_on_support(graph, body, yaw, start, command, duration)


def command_stays_on_support(graph, body, yaw, start, command, duration):
    """Check a single command from an already matched support node."""
    valid = np.ones(1, dtype=bool)
    step_on_support(graph, body[None, :2], np.array([yaw]), np.array([start]), command[None], duration, valid)
    return bool(valid[0])
