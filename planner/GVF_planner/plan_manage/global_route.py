"""Sample a world-frame global reference and choose forward local goals."""

from dataclasses import dataclass

import numpy as np

from common.planning.rolling_reference import arc_lengths, remaining_reference, sample_reference

GLOBAL_LOOKAHEAD_M = 2.4


@dataclass
class GlobalRoute:
    """采样后的全局路线、累计里程与当前进度。"""

    points: np.ndarray
    arc: np.ndarray
    progress: float | None = None

    @classmethod
    def sampled(cls, points, spacing):
        """按固定间距采样全局路径并构造 GlobalRoute。"""
        samples = sample_reference(points, spacing)
        return cls(samples, arc_lengths(samples))

    def targets(self, body, bounds):
        """Return nearby forward samples in descending order of route progress."""
        if self.progress is None:
            _, _, self.progress, _, _ = remaining_reference(self.points, body)
        else:
            first = max(0, np.searchsorted(self.arc, self.progress, side="right") - 1)
            end = min(len(self.arc), np.searchsorted(self.arc, self.progress + 1.5) + 1)
            if end - first >= 2:
                _, _, local, _, _ = remaining_reference(self.points[first:end], body)
                self.progress = max(self.progress, self.arc[first] + local)
        candidates = np.flatnonzero(
            (self.arc > self.progress + 0.20) & (self.arc <= self.progress + GLOBAL_LOOKAHEAD_M)
        )
        if not len(candidates):
            return (self.points[-1],)
        inside = ((self.points[candidates] >= bounds[0]) & (self.points[candidates] < bounds[1])).all(axis=1)
        if not inside.any():
            return (self.points[candidates[0]],)
        # Try the farthest in-box sample first, with shorter targets available at a blocked turn.
        indices = candidates[inside][::-1]
        targets = [indices[0]]
        for i in indices[1:]:
            if self.arc[targets[-1]] - self.arc[i] >= 0.30:
                targets.append(i)
        if targets[-1] != indices[-1]:
            targets.append(indices[-1])
        return tuple(self.points[targets])
