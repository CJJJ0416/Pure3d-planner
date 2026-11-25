"""VST long-route local-goal schedule, with no short final tail."""
from dataclasses import dataclass
import numpy as np
from .config import Config


def sample_waypoints(xyz, minimum=3.):
    """Require BOTH 3D arc and chord >= minimum between successive goals.

    xyz contains real layer-matched body reference positions. A short tail is
    merged by removing the preceding checkpoint, never published as a new goal.
    """
    p = np.asarray(xyz, float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or not np.isfinite(p).all() or minimum <= 0:
        raise ValueError('Invalid physical route or waypoint spacing')
    arc = np.r_[0., np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
    selected = [0]
    for i in range(1, len(p)-1):
        last = selected[-1]
        if arc[i]-arc[last] >= minimum-1e-7 and np.linalg.norm(p[i]-p[last]) >= minimum-1e-7:
            selected.append(i)
    final = len(p)-1
    while len(selected) > 1 and (arc[final]-arc[selected[-1]] < minimum-1e-7
                                   or np.linalg.norm(p[final]-p[selected[-1]]) < minimum-1e-7):
        selected.pop()
    if arc[final]-arc[selected[-1]] < minimum-1e-7 or np.linalg.norm(p[final]-p[selected[-1]]) < minimum-1e-7:
        raise ValueError('Route cannot end with a >=3m goal interval')
    selected.append(final)
    selected = np.asarray(selected, np.int32)
    return dict(xyz=p[selected].astype(np.float32), indices=selected, arc=arc[selected],
                interval_arc=np.diff(arc[selected]), interval_chord=np.linalg.norm(np.diff(p[selected], axis=0), axis=1))


@dataclass
class WaypointScheduler:
    points: np.ndarray
    index: int = 1
    xy_tolerance: float = Config().local_goal_xy_tolerance
    z_tolerance: float = Config().local_goal_z_tolerance

    @property
    def done(self):
        return self.index >= len(self.points)

    @property
    def goal(self):
        return None if self.done else self.points[self.index].copy()

    def update(self, actual_body_xyz):
        """Advance on feedback, never on planned time or predicted arrival."""
        if self.done:
            return False
        d = np.asarray(actual_body_xyz)-self.points[self.index]
        if np.linalg.norm(d[:2]) <= self.xy_tolerance and abs(d[2]) <= self.z_tolerance:
            self.index += 1
            return True
        return False
