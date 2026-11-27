"""Sample and refine velocity sequences on the GVF support graph."""

from dataclasses import dataclass

import numpy as np

from ..config.settings import DEFAULT_SETTINGS
from ..path_searching.mppi import sample_mppi_paths
from .support_motion import command_has_support as command_has_support, match_body as match_body
from .velocity_rollout import evaluate_rollouts, reference_samples, seed_controls


@dataclass(frozen=True)
class VelocityDebug:
    """MPPI 调试数据：参考轨迹、候选与阶段信息。"""

    reference_xyz: np.ndarray
    goal_xyz: np.ndarray
    seed_xyz: np.ndarray
    center_xyz: np.ndarray
    batches: tuple[tuple[np.ndarray, np.ndarray], ...]
    goal_kind: str = "support_goal"


@dataclass(frozen=True)
class VelocityGuidance:
    """速度规划使用的目标/引导输入。"""

    input_goal_xyz: np.ndarray | None
    terminal_kind: str
    terminal_support_xyz: np.ndarray
    path_end_support_xyz: np.ndarray


@dataclass(frozen=True)
class VelocityPlan:
    """MPPI 控制序列及对应预测轨迹。"""

    controls: np.ndarray
    body_xyz: np.ndarray
    score: float
    eligible_per_round: tuple[int, ...]
    heading_rad: float
    debug: VelocityDebug | None = None
    guidance: VelocityGuidance | None = None

    @property
    def command(self):
        """返回当前计划的首个速度命令。"""
        return self.controls[0]


def plan_velocity(
    graph,
    goal,
    risk,
    body,
    yaw,
    body_height,
    measured,
    *,
    warm=None,
    seed=0,
    debug=False,
    settings=DEFAULT_SETTINGS.velocity,
    previous_command=None,
    target_xyz=None,
    start_node=None
):
    """Return the best checked velocity sequence, with optional rollout diagnostics."""
    body = np.asarray(body, dtype=float)
    measured = np.asarray(measured, dtype=float)
    risk = np.asarray(risk, dtype=float)
    if (
        body.shape != (3,)
        or measured.shape != (3,)
        or not np.isfinite([*body, *measured, yaw, body_height]).all()
        or body_height <= 0.0
    ):
        raise ValueError("Invalid velocity planning inputs")
    if warm is not None:
        warm = np.asarray(warm, dtype=float)
        if warm.shape != (settings.steps, 3) or not np.isfinite(warm).all():
            raise ValueError("Expected one finite warm-start twist per horizon step")
    if previous_command is not None:
        previous_command = np.asarray(previous_command, dtype=float)
        if previous_command.shape != (3,) or not np.isfinite(previous_command).all():
            raise ValueError("Expected one finite previous command")
    start = match_body(graph, body, body_height) if start_node is None else start_node
    if start < 0 or goal.successor[start] < 0:
        return None

    rng = np.random.default_rng(seed)
    # The path sampler validates the C values and finds a seed on legal edges.
    paths = sample_mppi_paths(graph, goal, risk, start, samples=128, seed=rng).ranking.with_risk
    if not paths:
        return None
    offset = [0.0, 0.0, body[2] - graph.xyz[start, 2]]
    route_nodes = np.asarray(paths[0].nodes)
    route = np.vstack((body, graph.xyz[route_nodes[1:]] + offset))
    step_distance = min(settings.nominal_speed_mps, settings.max_velocity[0]) * settings.dt_s
    steps, headings = reference_samples(route[:, :2], settings, step_distance)
    nominal = seed_controls(steps, headings, yaw, settings)
    turn_only = seed_controls(np.zeros_like(steps), np.full_like(headings, headings[0]), yaw, settings)
    clearance = graph.tomo.field.risk_clearance_m
    deficit = np.maximum(0.0, (clearance - risk) / clearance)
    counts = []
    batches = []
    best = None
    for _ in range(settings.rounds):
        noise = rng.normal(size=(settings.samples, settings.steps, 3)) * settings.velocity_noise
        noise[:, 1:] = 0.55 * noise[:, :-1] + 0.45 * noise[:, 1:]
        controls = nominal + noise
        # Include the previous center, a slower version, a turn in place and
        # the checked execution suffix alongside the perturbed samples.
        controls[0] = nominal
        controls[1] = 0.6 * nominal
        controls[2] = turn_only
        if warm is not None:
            controls[3] = warm
        scores, trace, controls = evaluate_rollouts(
            graph,
            goal,
            deficit,
            body,
            yaw,
            start,
            measured,
            controls,
            headings,
            settings,
            step_distance,
            previous_command,
        )
        if debug:
            batches.append((trace, scores))
        eligible = np.flatnonzero(np.isfinite(scores))
        counts.append(len(eligible))
        if not len(eligible):
            nominal *= 0.6
            continue
        index = int(scores.argmin())
        if best is None or scores[index] < best[0]:
            best = float(scores[index]), controls[index].copy(), trace[index].copy()
        weights = np.exp(-(scores[eligible] - scores[index]) / settings.temperature)
        nominal = np.average(controls[eligible], axis=0, weights=weights)

    # Averaging feasible commands can lead outside the graph. Recheck the
    # new center before comparing it with the sampled winner.
    scores, trace, bounded = evaluate_rollouts(
        graph,
        goal,
        deficit,
        body,
        yaw,
        start,
        measured,
        nominal[None],
        headings,
        settings,
        step_distance,
        previous_command,
    )
    center_xyz = trace[0]
    if np.isfinite(scores[0]) and (best is None or scores[0] < best[0]):
        best = float(scores[0]), bounded[0], trace[0]
    if best is None:
        return None
    score, controls, trace = best
    details = (
        VelocityDebug(
            route, graph.xyz[goal.goal_node] + offset, batches[0][0][0], center_xyz, tuple(batches), goal.kind
        )
        if debug
        else None
    )
    input_goal = None if target_xyz is None else np.asarray(target_xyz, dtype=float)
    guidance = VelocityGuidance(input_goal, goal.kind, graph.xyz[goal.goal_node], graph.xyz[route_nodes[-1]])
    return VelocityPlan(controls, trace, score, tuple(counts), float(headings[0]), details, guidance)
