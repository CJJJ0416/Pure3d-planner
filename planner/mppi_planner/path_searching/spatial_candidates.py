"""Planner-owned graph/tree scores with stratified spatial endpoint selection.

Aggregate tree lengths by parent doubling, then backtrack only the selected
endpoints. This avoids Python traversal and route NMS for thousands of nodes.
"""

from time import perf_counter

import numpy as np
from scipy.sparse.csgraph import dijkstra

from planner.mppi_planner.plan_env.support_graph.candidates import CandidateOptions, backtrack, score_features


def query(search, start, goal, options=None):
    """在已观测支撑图上做一次树搜索并返回分方向空间候选。"""
    options = options or CandidateOptions(max_candidates=32, direction_sectors=16)
    began = perf_counter()
    goal = np.asarray(goal, dtype=float)
    limit = options.horizon_m * (1.0 + search.astar_cost_weight * search.cost_limit)
    distance, parent = dijkstra(
        search.graph, directed=True, indices=start, return_predecessors=True, limit=limit
    )
    reached = np.isfinite(distance)
    ancestor = np.where(parent >= 0, parent, np.arange(len(parent))).astype(np.int64)
    edge = np.linalg.norm(search.xyz - search.xyz[ancestor], axis=1)
    sums = np.c_[edge, edge * (search.cost + search.cost[ancestor]) / 2.0]
    # Unreachable nodes and the root point to themselves with zero edge length.
    for _ in range(max(1, len(parent).bit_length())):
        sums = sums + sums[ancestor]
        next_ancestor = ancestor[ancestor]
        if np.array_equal(next_ancestor, ancestor):
            break
        ancestor = next_ancestor
    length, integral = sums.T
    error = np.linalg.norm(search.xyz - goal, axis=1)
    eligible = reached & (length >= options.minimum_length_m) & (length <= options.horizon_m + 1e-7)
    eligible |= (
        reached & (error <= options.goal_tolerance_m) & (length > 1e-8) & (length <= options.horizon_m + 1e-7)
    )
    ids = np.flatnonzero(eligible)
    candidates = []
    if len(ids):
        root = search.xyz[start]
        delta = goal - root
        delta -= (delta @ search.up) * search.up
        if np.linalg.norm(delta) < 1e-8:
            delta = np.array([1.0, 0.0, 0.0])
            delta -= (delta @ search.up) * search.up
        delta /= np.linalg.norm(delta)
        offsets = search.xyz[ids] - root
        angles = np.arctan2(offsets @ np.cross(search.up, delta), offsets @ delta)
        sectors = max(options.direction_sectors, 1)
        direction = np.floor((angles + np.pi) * sectors / (2 * np.pi)).astype(int) % sectors
        radial = (length[ids] > (options.minimum_length_m + options.horizon_m) / 2.0).astype(int)
        bins = direction * 2 + radial
        zprogress = abs(float((root - goal) @ search.up)) - np.abs((search.xyz[ids] - goal) @ search.up)
        progress = float(np.linalg.norm(root - goal)) - error[ids]
        scores = score_features(
            zprogress,
            progress,
            integral[ids],
            options.horizon_m,
            search.cost_limit,
            options.z_weight,
            options.xyz_weight,
            options.cost_weight,
        )
        order = np.lexsort((ids, length[ids], -scores, bins))
        _, first = np.unique(bins[order], return_index=True)
        selected = order[first]
        # Keep the best goal-progress choice even when its bin contains another
        # endpoint. Diverse branches still enter different optimizer groups.
        selected = np.unique(np.r_[selected, np.argmax(scores)])
        selected = selected[np.lexsort((ids[selected], length[ids[selected]], -scores[selected]))]
        for i in selected[: options.max_candidates]:
            node = int(ids[i])
            path = backtrack(parent, start, node)
            candidates.append(
                dict(
                    node_path=path,
                    node_id=node,
                    length_m=float(length[node]),
                    integral_cost_m=float(integral[node]),
                    score=float(scores[i]),
                    direction_sector=int(direction[i]),
                )
            )
    return dict(
        candidates=candidates,
        parents=parent,
        distances=distance,
        metrics=dict(
            reached_nodes=int(reached.sum()),
            eligible_endpoints=len(ids),
            graph_search_calls=1,
            total_query_s=perf_counter() - began,
            endpoint_selection="16 direction sectors x 2 radial bands",
            tree_aggregation="vectorized parent doubling",
        ),
    )
