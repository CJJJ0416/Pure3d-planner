"""Blend recent CostHead scores for supports that also exist in the latest graph."""

from collections import deque

import numpy as np


class CostHistory:
    """Reuse recent A values only for the same observed support."""

    def __init__(self, window_s, weight):
        self.window_ns = window_s * 1e9
        self.weight = weight
        self.frames = deque(maxlen=2)
        self.latest = None

    def score(self, graph, stamp):
        """按图对象与时间戳缓存/复用风险评分结果。"""
        if self.latest is not None and self.latest[0] is graph:
            return self.latest[1]
        # A reset or rewind starts a new observation history.
        if self.frames and stamp <= self.frames[-1][0]:
            self.frames.clear()
        while self.frames and stamp - self.frames[0][0] >= self.window_ns:
            self.frames.popleft()

        weighted_cost = np.zeros(len(graph.xyz))
        history_weight = np.zeros(len(graph.xyz))
        for older, previous in self.frames:
            tomo = previous.tomo
            xy = (graph.xyz[:, :2] - tomo.origin) / tomo.resolution
            cells = np.rint(xy).astype(int)
            shape = np.array(tomo.ground.shape[1:])
            same_xy = (abs(xy - cells) < 1e-3).all(axis=1)
            keep = np.flatnonzero(same_xy & ((cells >= 0) & (cells < shape)).all(axis=1))
            x, y = cells[keep].T
            dz = abs(tomo.ground[:, x, y] - graph.xyz[keep, 2])
            allowed = (previous.ids[:, x, y] >= 0) & (dz <= graph.tomo.field.surface_cluster_m)
            layers = np.where(allowed, dz, np.inf).argmin(axis=0)
            valid = allowed.any(axis=0)
            rows = keep[valid]
            confidence = 1.0 - (stamp - older) / self.window_ns
            weighted_cost[rows] += confidence * tomo.feature_cost[layers[valid], x[valid], y[valid]]
            history_weight[rows] += confidence

        blended = (graph.cost + self.weight * weighted_cost) / (1.0 + self.weight * history_weight)
        self.frames.append((stamp, graph))
        self.latest = graph, blended
        return blended
