"""Planner-owned farthest-first route diversity."""
import numpy as np
from .candidates import resample_path

class RouteDiversity:
    def __init__(self):
        self.paths = []

    def select_paths(self, state, heading):
        """Best continuation plus farthest-first route diversity, as in Light NMS."""
        if not self.paths:
            return [None] * 8
        samples = np.array([resample_path(path, 24) for path in self.paths])
        chosen = [0]
        while len(chosen) < min(8, len(self.paths)):
            separation = np.min(
                [np.sqrt(np.mean(np.sum((samples - samples[i]) ** 2, axis=2), axis=1)) for i in chosen],
                axis=0,
            )
            separation[chosen] = -1.0
            candidate = int(np.argmax(separation))
            if separation[candidate] < 0.25:
                break
            chosen.append(candidate)
        return [self.paths[i] for i in chosen] + [None] * (8 - len(chosen))
