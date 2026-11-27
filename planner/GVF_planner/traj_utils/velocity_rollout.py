"""Generate reference controls and score bounded velocity rollouts."""

import numpy as np

from .support_motion import step_on_support


def _wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def _heading_rate(error, settings):
    limit = settings.max_velocity[2]
    return np.clip(settings.yaw_gain * error, -limit, limit)


def reference_samples(route, settings, step_distance):
    """Sample XY velocities and preview headings along the reference route."""
    # The support path moves to a different XY cell at every edge.
    arc = np.r_[0.0, np.linalg.norm(np.diff(route, axis=0), axis=1).cumsum()]
    query = np.arange(settings.steps + 1) * step_distance

    def sample(distance):
        """按弧长在全局路线上插值采样 XYZ。"""
        return np.column_stack([np.interp(distance, arc, axis) for axis in route.T])

    preview = min(0.32, arc[-1])
    base = np.minimum(query[:-1], arc[-1] - preview)
    ahead = sample(base + preview) - sample(base)
    return np.diff(sample(query), axis=0) / settings.dt_s, np.arctan2(ahead[:, 1], ahead[:, 0])


def seed_controls(steps, headings, yaw, settings):
    """Convert the world-frame reference velocities into body-frame controls."""
    controls = np.zeros((settings.steps, 3))
    for i, ((vx, vy), heading) in enumerate(zip(steps, headings)):
        error = _wrap(heading - yaw)
        wz = _heading_rate(error, settings)
        mid = yaw + wz * settings.dt_s / 2
        c, s = np.cos(mid), np.sin(mid)
        align = max(0.0, np.cos(error))
        controls[i] = align * (vx * c + vy * s), align * (-vx * s + vy * c), wz
        yaw += wz * settings.dt_s
    return controls


def _limit_controls(controls, measured, settings):
    """Project setpoints from measured twist and reject unreachable constraint intersections."""
    bounded = np.empty_like(controls)
    dt, limit = settings.dt_s, settings.max_velocity
    current = np.broadcast_to(measured.clip(-limit, limit), (len(controls), 3)).copy()
    acceleration = np.zeros_like(current)
    jerk_step = settings.max_jerk * dt
    feasible = np.ones(len(controls), dtype=bool)
    for i in range(settings.steps):
        lower = np.maximum(
            np.maximum(-settings.max_acceleration, acceleration - jerk_step), (-limit - current) / dt
        )
        upper = np.minimum(
            np.minimum(settings.max_acceleration, acceleration + jerk_step), (limit - current) / dt
        )
        feasible &= (lower <= upper + 1e-10).all(axis=1)
        acceleration = np.clip((controls[:, i] - current) / dt, lower, upper)
        current = (current + acceleration * dt).clip(-limit, limit)
        bounded[:, i] = current
    return bounded, feasible


def evaluate_rollouts(
    graph,
    goal,
    risk_deficit,
    body,
    yaw,
    start,
    measured,
    controls,
    headings,
    settings,
    step_distance,
    previous_command,
):
    """Score a batch and assign infinite cost to invalid rollouts."""
    size = len(controls)
    trace = np.empty((size, settings.steps + 1, 3))
    trace[:, 0] = body
    xy = trace[:, 0, :2]
    initial_error = _wrap(headings[0] - yaw)
    yaw = np.full(size, yaw, dtype=float)
    nodes = np.full(size, start, dtype=int)
    offset = body[2] - graph.xyz[start, 2]
    controls, valid = _limit_controls(controls, measured, settings)
    c_cost = np.zeros(size)
    heading_cost = np.zeros(size)
    travel = np.zeros(size)
    for i in range(settings.steps):
        xy, yaw, nodes, penalty = step_on_support(
            graph, xy, yaw, nodes, controls[:, i], settings.dt_s, valid, risk_deficit
        )
        c_cost += penalty
        travel += settings.dt_s * np.linalg.norm(controls[:, i, :2], axis=1)
        ref_index = np.minimum(np.rint(travel / step_distance).astype(int), settings.steps - 1)
        heading_error = 1.0 - np.cos(yaw - headings[ref_index])
        heading_cost += settings.yaw_tracking_weight * settings.dt_s * heading_error
        trace[:, i + 1, :2] = xy
        trace[:, i + 1, 2] = graph.xyz[nodes, 2] + offset

    value_change = goal.value[nodes] - goal.value[start]
    target_z = graph.xyz[goal.goal_node, 2]
    height_change = abs(graph.xyz[nodes, 2] - target_z) - abs(graph.xyz[start, 2] - target_z)
    # The graph value changes at cell crossings. Also credit movement
    # toward the successor while the rollout remains inside its final cell.
    subcell_progress = np.einsum("nd,nd->n", xy - graph.xyz[nodes, :2], goal.direction[nodes, :2])
    change = np.diff(controls, axis=1, prepend=np.broadcast_to(measured, (size, 1, 3)))
    smoothness = (np.square(change) @ np.array([0.07, 0.07, 0.025])).sum(axis=1)
    maneuver = settings.dt_s * (np.square(controls[:, :, 1:]) @ np.array([0.2, 0.035])).sum(axis=1)
    # A large turn can need its own first horizon in a narrow space.
    turning_in_place = (
        (abs(initial_error) >= 0.7)
        & (travel <= 1e-8)
        & (abs(_wrap(yaw - headings[0])) < abs(initial_error) - 0.2)
    )
    valid &= (value_change < -1e-9) | turning_in_place
    first_turn_cost = settings.yaw_first_step_weight * np.square(
        controls[:, 0, 2] - _heading_rate(initial_error, settings)
    )
    score = (
        value_change
        - subcell_progress
        + settings.rollout_height_weight * height_change
        + graph.tomo.field.risk_velocity_weight * c_cost
        + smoothness
        + maneuver
        + heading_cost
        + settings.yaw_terminal_weight * heading_error
        + first_turn_cost
    )
    if previous_command is not None:
        change_at_switch = (controls[:, 0] - previous_command) / settings.max_velocity
        score += settings.history_switch_weight * np.square(change_at_switch).sum(axis=1)
    return np.where(valid, score, np.inf), trace, controls
