"""Planner-independent, one-time connection from a blind start to observed routes.

All XYZ inputs share a gravity-aligned frame and the same body reference height.
The caller supplies current connected candidates and may supply a connector check.
No map points, predicted costs, goals, velocities or ROS state are modified here.
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class StartAccessConfig:
    radius_m: float = 1.0
    height_tolerance_m: float = 0.12
    attachment_tolerance_m: float = 0.16
    anchor_match_m: float = 0.1
    cost_limit: float = 0.8

    def __post_init__(self):
        values = [
            self.radius_m,
            self.height_tolerance_m,
            self.attachment_tolerance_m,
            self.anchor_match_m,
            self.cost_limit,
        ]
        if not np.isfinite(values).all() or self.radius_m < 0 or min(values[1:]) <= 0:
            raise ValueError('Invalid start access parameters')


@dataclass
class StartAccessState:
    origin: np.ndarray | None = None
    anchor: np.ndarray | None = None
    completed: bool = False
    revision: int = 0
    reselections: int = 0

    def reset(self):
        """Explicit new localization episode. Goal changes must not call reset()."""
        self.origin = self.anchor = None
        self.completed = False
        self.revision = self.reselections = 0


@dataclass(frozen=True)
class StartAccessResult:
    status: str
    reason: str
    candidate_index: int | None
    origin: np.ndarray | None
    anchor: np.ndarray | None
    map_version: object
    completed: bool
    revision: int
    reselections: int
    segment_start: np.ndarray | None = None

    @property
    def active(self):
        return self.status == 'connecting'

    def record(self):
        return dict(
            active=self.active,
            status=self.status,
            reason=self.reason,
            candidate_index=self.candidate_index,
            origin_body=None if self.origin is None else self.origin.tolist(),
            anchor_body=None if self.anchor is None else self.anchor.tolist(),
            segment_start_body=None if self.segment_start is None else self.segment_start.tolist(),
            map_version=self.map_version,
            completed=self.completed,
            revision=self.revision,
            reselections=self.reselections,
        )

    def path(self, spacing_m=.1):
        """Sample the private connection for A*, spline or trajectory adapters."""
        if not np.isfinite(spacing_m) or spacing_m <= 0:
            raise ValueError('Expected positive connector sampling distance')
        if not self.active:
            return np.empty((0, 3))
        start = self.origin if self.segment_start is None else self.segment_start
        length = np.linalg.norm(self.anchor - start)
        count = max(2, int(np.ceil(length / spacing_m)) + 1)
        return np.linspace(start, self.anchor, count)


def resolve_start_access(
    state: StartAccessState,
    position,
    candidate_xyz,
    candidate_cost,
    connected,
    *,
    config=StartAccessConfig(),
    map_version=None,
    attached=False,
    map_fresh=True,
    connector_allowed: Callable[[np.ndarray, np.ndarray], bool] | None = None,
) -> StartAccessResult:
    """Resolve a current endpoint without retaining stale array indices.

    Candidate IDs are row indices into this call's arrays. ``connected`` is the
    planner's outgoing-route validity mask. ``attached`` means its normal start
    query already succeeds. A connector checker, when supplied, receives the
    current body position and candidate and must validate the remaining connection.
    The original position remains the bound of the one-time blind region.
    """
    position = np.asarray(position, dtype=float)
    xyz = np.asarray(candidate_xyz, dtype=float).reshape(-1, 3)
    cost = np.asarray(candidate_cost, dtype=float)
    connected = np.asarray(connected, dtype=bool)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError('Expected finite body XYZ')
    if cost.shape != (len(xyz),) or connected.shape != cost.shape:
        raise ValueError('Candidate arrays must have matching lengths')

    def result(status, reason, index=None, anchor=None):
        selected_anchor = state.anchor if anchor is None else anchor
        return StartAccessResult(
            status=status,
            reason=reason,
            candidate_index=index,
            origin=None if state.origin is None else state.origin.copy(),
            anchor=None if selected_anchor is None else selected_anchor.copy(),
            map_version=map_version,
            completed=state.completed,
            revision=state.revision,
            reselections=state.reselections,
            segment_start=position.copy(),
        )

    if not map_fresh:
        return result('waiting', 'stale_map')
    if state.completed:
        return result('complete', 'initial_access_completed')
    if attached:
        state.completed = True
        return result('complete', 'observed_start_attached')
    if state.origin is None:
        state.origin = position.copy()
    if config.radius_m == 0:
        return result('waiting', 'initial_access_disabled')
    displacement = np.linalg.norm(position - state.origin)
    if (
        displacement > config.radius_m + 1e-7
        or abs(position[2] - state.origin[2]) > config.height_tolerance_m + 1e-7
    ):
        return result('waiting', 'outside_initial_region')

    offset = xyz - state.origin
    distance_from_origin = np.linalg.norm(offset, axis=1)
    valid = (
        np.isfinite(xyz).all(axis=1)
        & np.isfinite(cost)
        & connected
        & (cost >= 0)
        & (cost < config.cost_limit)
        & (distance_from_origin <= config.radius_m + 1e-7)
        & (abs(offset[:, 2]) <= config.height_tolerance_m + 1e-7)
        & (np.linalg.norm(offset[:, :2], axis=1) > 1e-7)
    )
    if connector_allowed is not None:
        for i in np.flatnonzero(valid):
            valid[i] = bool(connector_allowed(position.copy(), xyz[i].copy()))
    ids = np.flatnonzero(valid)
    if not len(ids):
        return result('waiting', 'no_valid_connected_anchor')

    if state.anchor is not None:
        distance = np.linalg.norm(xyz[ids] - state.anchor, axis=1)
        stable = distance <= config.anchor_match_m + 1e-7
        if stable.any():
            choices = ids[stable]
            i = int(choices[np.lexsort((choices, cost[choices], distance[stable]))[0]])
            # Preserve the physical anchor reference, rebinding only its current ID.
            return result('connecting', 'anchor_revalidated', i, xyz[i])
        if displacement > config.attachment_tolerance_m + 1e-7:
            return result('waiting', 'anchor_lost_after_departure')

    distance = distance_from_origin[ids]
    i = int(ids[np.lexsort((ids, cost[ids], distance))[0]])
    reselected = state.anchor is not None
    state.anchor = xyz[i].copy()
    state.revision += 1
    state.reselections += int(reselected)
    reason = 'anchor_reselected' if reselected else 'anchor_selected'
    return result('connecting', reason, i, xyz[i])


def connector_coordinates(points, origin, anchor, width_m, radius_m, *, bounds_origin=None):
    """Return progress and bounded corridor membership for XY or XYZ queries."""
    points = np.asarray(points, dtype=float)
    if points.ndim < 2 or points.shape[-1] not in (2, 3):
        raise ValueError('Expected XY or XYZ query points')
    if not np.isfinite([width_m, radius_m]).all() or min(width_m, radius_m) <= 0:
        raise ValueError('Expected positive corridor width and radius')
    dimensions = points.shape[-1]
    bounds_origin = origin if bounds_origin is None else bounds_origin
    bounds_origin = np.asarray(bounds_origin)[:dimensions]
    origin, anchor = np.asarray(origin)[:dimensions], np.asarray(anchor)[:dimensions]
    points = points.reshape(-1, dimensions)
    axis = anchor - origin
    fraction = (points - origin) @ axis / max(axis @ axis, 1e-12)
    nearest = origin + np.clip(fraction, 0., 1.)[:, None] * axis
    valid = (
        np.isfinite(points).all(axis=1)
        & (np.linalg.norm(points - nearest, axis=1) <= width_m + 1e-7)
        & (np.linalg.norm(points - bounds_origin, axis=1) <= radius_m + 1e-7)
    )
    return fraction, valid
