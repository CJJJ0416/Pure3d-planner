"""Regression tests for support admission and three-dimensional guidance."""

import unittest

import numpy as np

from planner.GVF_planner.path_searching.mppi import sample_mppi_paths
from planner.GVF_planner.plan_env.cost_field.goal_value import build_goal_field, select_goal_field
from planner.GVF_planner.plan_env.cost_field.tomogram import SupportGraph, Tomogram
from planner.GVF_planner.plan_manage.support_handoff import reached_goal_support

HEIGHT = 0.32


def make_graph(ground, cost=None, observed=None):
    """由 ground/cost 栅格构造测试用支撑图。"""
    if cost is None:
        cost = np.where(np.isfinite(ground), 0.10, np.nan)
    return SupportGraph(Tomogram(cost, ground, np.zeros(2), 0.10, True, observed_columns=observed))


def short_paths(graph, field, start):
    """生成短程 MPPI 路径并返回可达节点集合。"""
    return sample_mppi_paths(
        graph, field, np.full(len(graph.xyz), -0.05), start, samples=128
    ).ranking.with_risk


class HeightGuidanceTests(unittest.TestCase):
    """高度引导与起点/目标支撑行为的回归测试集。"""

    def test_two_adjacent_high_returns_cannot_confirm_each_other(self):
        """验证两个相邻高回波不能互相确认成可通行支撑。"""
        axis = np.arange(-0.45, 0.50, 0.10)
        xy = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
        flat = np.column_stack((xy, np.zeros(len(xy)), np.full(len(xy), 0.1)))
        pair = np.array([[0.05, 0.05, 0.137, 0.1], [0.15, 0.05, 0.137, 0.1]])
        bounds = np.array([[-0.5, -0.5, -2.0], [0.5, 0.5, 3.0]])
        for count in (1, 2):
            tomo = Tomogram.observed(
                np.vstack((flat, pair[:count])),
                bounds.mean(0),
                bounds=bounds,
                height_origin=HEIGHT,
                confirm_surfaces=True,
            )
            self.assertAlmostEqual(np.nanmax(tomo.ground), 0.0)
            self.assertTrue(tomo.observed_columns.all())
            graph = SupportGraph(tomo)
            start = graph.match_column([-0.35, 0.05, 0.0])
            field = build_goal_field(
                graph, [2.0, 0.05, 1.0], start_node=start, bounds=bounds, body_height=HEIGHT
            )
            self.assertEqual(field.kind, "box_exit")
            self.assertAlmostEqual(graph.xyz[short_paths(graph, field, start)[0].nodes[-1], 2], 0.0)

    def test_sparse_ramp_keeps_real_height(self):
        """验证稀疏坡道仍保留真实高度。"""
        xy = np.array([(x / 10.0, y / 10.0) for x in range(-4, 10) for y in range(-4, 5)])
        cloud = np.column_stack((xy, xy @ [0.532, 0.266], np.full(len(xy), 0.1)))
        bounds = np.array([[-0.45, -0.45, -2.0], [1.05, 0.55, 2.0]])
        tomo = Tomogram.observed(
            cloud, bounds.mean(0), bounds=bounds, height_origin=HEIGHT, confirm_surfaces=True
        )
        graph = SupportGraph(tomo)
        start = graph.match_column([0.0, 0.0, 0.0])
        field = build_goal_field(
            graph, [0.6, 0.0, HEIGHT + 0.6 * 0.532], start_node=start, bounds=bounds, body_height=HEIGHT
        )
        self.assertEqual(field.kind, "support_goal")
        self.assertGreater(field.reference_z, 0.30)
        self.assertGreaterEqual(field.successor[start], 0)

    def test_detour_to_exact_support_in_both_directions(self):
        """验证双向都能绕行到精确支撑点。"""
        ground = np.full((2, 18, 11), np.nan)
        ground[0, 1:16, 2:5] = 0.0
        ground[1, 1:5, 2:9] = 0.10
        ground[1, 4:16, 5:9] = 0.10
        ground[1, 14:16, 4] = 0.0
        graph = make_graph(ground)
        lower, upper = np.array([0.2, 0.3, HEIGHT]), np.array([0.2, 0.3, HEIGHT + 0.10])
        for body, goal, direction in ((lower, upper, 1), (upper, lower, -1)):
            start = graph.match_column(body - [0.0, 0.0, HEIGHT])
            field = build_goal_field(graph, goal, body_height=HEIGHT, start_node=start)
            self.assertEqual(field.kind, "support_goal")
            self.assertFalse(reached_goal_support(graph, body, goal, HEIGHT))
            nodes = [start]
            while field.successor[nodes[-1]] >= 0:
                nodes.append(field.successor[nodes[-1]])
            self.assertGreater(graph.xyz[nodes, 0].max(), 1.3)
            self.assertTrue(
                reached_goal_support(graph, graph.xyz[nodes[-1]] + [0.0, 0.0, HEIGHT], goal, HEIGHT)
            )
            path = short_paths(graph, field, start)[0]
            self.assertGreaterEqual(direction * (graph.xyz[path.nodes[-1], 2] - graph.xyz[start, 2]), 0.0)
            self.assertTrue(all(b in graph.neighbors[a] for a, b in zip(path.nodes, path.nodes[1:])))

    def test_terminal_height_prefers_legal_continuous_channels_in_both_directions(self):
        """验证终点高度优先选择双向合法连续通道。"""
        bounds = [[-0.05, -0.05, -2.0], [1.75, 1.45, 3.0]]
        for direction in (1, -1):
            for continuous in (False, True):
                ground = np.zeros((1, 18, 15))
                ground[0, 4:15, 6:8] = (0.08 if continuous else 0.24) * direction
                ground[0, 4:15, 8:10] = (0.16 if continuous else 0.24) * direction
                ground[0, 4:15, 10:12] = 0.24 * direction
                graph = make_graph(ground)
                start = graph.match_column([0.2, 0.2, 0.0])
                field = build_goal_field(
                    graph,
                    [2.2, 0.95, HEIGHT + 0.7 * direction],
                    body_height=HEIGHT,
                    start_node=start,
                    bounds=bounds,
                )
                if continuous:
                    self.assertEqual(field.kind, "height_channel")
                    self.assertAlmostEqual(graph.xyz[field.goal_node, 2], 0.24 * direction)
                    self.assertGreater(
                        direction * graph.xyz[short_paths(graph, field, start)[0].nodes[-1], 2], 0.10
                    )
                else:
                    self.assertEqual(field.kind, "box_exit")

    def test_only_raw_unknown_columns_create_in_box_frontiers(self):
        """验证只有原始未知列才会产生盒内前沿。"""
        bounds = np.array([[-0.05, -0.05, -2.0], [0.95, 0.95, 3.0]])
        ground = np.zeros((1, 10, 10))
        ground[:, 8:, :] = np.nan
        start_xyz, goal_xyz = [0.3, 0.5, 0.0], [0.9, 0.5, HEIGHT + 0.6]
        observed = np.ones((10, 10), dtype=bool)
        for last_columns_seen in (False, True):
            observed[8:] = last_columns_seen
            graph = make_graph(ground, observed=observed)
            start = graph.match_column(start_xyz)
            field = build_goal_field(graph, goal_xyz, body_height=HEIGHT, start_node=start, bounds=bounds)
            if last_columns_seen:
                self.assertEqual(field.kind, "no_reachable_frontier")
                self.assertEqual(field.goal_node, -1)
            else:
                self.assertEqual(field.kind, "frontier")
                self.assertEqual(set(graph.cells[list(field.exit_nodes), 1]), {7})
                self.assertFalse(
                    reached_goal_support(
                        graph, graph.xyz[field.goal_node] + [0.0, 0.0, HEIGHT], goal_xyz, HEIGHT
                    )
                )

    def test_box_exit_respects_blocked_side_and_recomputes_after_rolling(self):
        """验证盒出口尊重阻塞侧且滚动后重算。"""
        box = np.array([[-0.05, -0.05, -2.0], [0.95, 0.95, 3.0]])
        ground = np.zeros((1, 10, 10))
        cost = np.full_like(ground, 0.1)
        cost[:, -1, 2:8] = 0.99
        target = np.array([1.15, 0.5, HEIGHT])
        graph = make_graph(ground, cost)
        start = graph.match_column([0.5, 0.5, 0.0])
        field = build_goal_field(graph, target, body_height=HEIGHT, start_node=start, bounds=box)
        self.assertEqual(field.kind, "box_exit")
        self.assertFalse(any(x == 9 and 2 <= y < 8 for x, y in graph.cells[list(field.exit_nodes), 1:]))
        rolled = SupportGraph(Tomogram(np.full_like(ground, 0.1), ground, np.array([0.5, 0.0]), 0.10, True))
        start = rolled.match_column([0.7, 0.5, 0.0])
        field = build_goal_field(
            rolled, target, body_height=HEIGHT, start_node=start, bounds=box + [0.5, 0.0, 0.0]
        )
        self.assertEqual(field.kind, "support_goal")
        self.assertGreaterEqual(field.successor[start], 0)

    def test_small_interior_observation_gap_is_not_a_frontier(self):
        """验证小的内部观测空洞不被误判为前沿。"""
        ground = np.zeros((1, 10, 10))
        ground[0, 5, 4:6] = np.nan
        graph = make_graph(ground)
        start = graph.match_column([0.3, 0.5, 0.0])
        field = build_goal_field(
            graph,
            [0.9, 0.5, HEIGHT + 0.6],
            body_height=HEIGHT,
            start_node=start,
            bounds=[[-0.05, -0.05, -2.0], [0.95, 0.95, 3.0]],
        )
        self.assertEqual(field.kind, "no_reachable_frontier")

    def test_later_exact_goal_precedes_first_unmatched_candidate(self):
        """验证后到的精确目标优先于先前未匹配候选。"""
        ground = np.zeros((1, 10, 10))
        ground[:, 8:] = np.nan
        graph = make_graph(ground)
        start = graph.match_column([0.3, 0.5, 0.0])
        exact = [0.6, 0.5, HEIGHT]
        field, target, failure = select_goal_field(
            graph,
            ([0.9, 0.5, HEIGHT + 0.6], exact),
            start_node=start,
            body_height=HEIGHT,
            bounds=[[-0.05, -0.05, -2.0], [0.95, 0.95, 3.0]],
        )
        self.assertIs(target, exact)
        self.assertIsNone(failure)
        self.assertEqual(field.kind, "support_goal")
