"""Regression tests for support admission and three-dimensional guidance."""

import unittest

import numpy as np

from planner.GVF_planner.path_searching.mppi import sample_mppi_paths
from planner.GVF_planner.plan_manage.start_access import can_attach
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


def trace(field, start):
    nodes = [start]
    while field.successor[nodes[-1]] >= 0:
        nodes.append(field.successor[nodes[-1]])
    return np.asarray(nodes)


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
                graph, [2.0, 0.05, 1.0], start_node=start, body_height=HEIGHT
            )
            self.assertEqual(field.kind, "reachable_support")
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
            graph, [0.6, 0.0, HEIGHT + 0.6 * 0.532], start_node=start, body_height=HEIGHT
        )
        self.assertEqual(field.kind, "reachable_support")
        self.assertGreater(graph.xyz[field.goal_node, 2], 0.30)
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
            self.assertEqual(field.kind, "reachable_support")
            self.assertFalse(reached_goal_support(graph, body, goal, HEIGHT))
            nodes = trace(field, start)
            self.assertGreater(graph.xyz[nodes, 0].max(), 1.3)
            self.assertTrue(
                reached_goal_support(graph, graph.xyz[nodes[-1]] + [0.0, 0.0, HEIGHT], goal, HEIGHT)
            )
            path = short_paths(graph, field, start)[0]
            self.assertGreaterEqual(direction * (graph.xyz[path.nodes[-1], 2] - graph.xyz[start, 2]), 0.0)
            self.assertTrue(all(b in graph.neighbors[a] for a, b in zip(path.nodes, path.nodes[1:])))

    def test_box_crossing_uses_same_xyz_score_on_both_sides(self):
        graph = make_graph(np.zeros((1, 10, 10)))
        start = graph.match_column([0.3, 0.5, 0.0])
        # The upper X face of this observation is 0.95. Neither target needs
        # to match a grid center to get the same reachable terminal.
        inside = build_goal_field(graph, [0.949, 0.5, HEIGHT], body_height=HEIGHT, start_node=start)
        outside = build_goal_field(graph, [0.951, 0.5, HEIGHT], body_height=HEIGHT, start_node=start)
        self.assertEqual(inside.goal_node, outside.goal_node)
        np.testing.assert_array_equal(inside.successor, outside.successor)
        np.testing.assert_allclose(graph.xyz[outside.goal_node], [0.9, 0.5, 0.0])

    def test_partial_height_progress_can_end_on_an_interior_support(self):
        for direction in (1, -1):
            ground = np.zeros((1, 18, 15))
            ground[0, 4:15, 6:8] = 0.08 * direction
            ground[0, 4:15, 8:10] = 0.16 * direction
            ground[0, 4:15, 10:12] = 0.24 * direction
            graph = make_graph(ground)
            start = graph.match_column([0.8, 0.2, 0.0])
            field = build_goal_field(
                graph, [0.8, 0.95, HEIGHT + 0.7 * direction], body_height=HEIGHT, start_node=start
            )
            x, y, z = graph.xyz[field.goal_node]
            self.assertAlmostEqual(x, 0.8)
            self.assertTrue(0.9 <= y <= 1.1)
            self.assertAlmostEqual(z, 0.24 * direction)
            paths = short_paths(graph, field, start)
            self.assertTrue(paths)
            self.assertGreater(direction * graph.xyz[paths[0].nodes[-1], 2], 0.10)

    def test_unreachable_target_floor_cannot_win_or_count_as_arrival(self):
        ground = np.empty((2, 10, 10))
        ground[0], ground[1] = 0.0, 0.6
        graph = make_graph(ground)
        start = graph.match_column([0.2, 0.5, 0.0])
        target = np.array([0.8, 0.5, HEIGHT + 0.6])
        field = build_goal_field(graph, target, body_height=HEIGHT, start_node=start)
        robot = graph.xyz[field.goal_node] + [0.0, 0.0, HEIGHT]
        np.testing.assert_allclose(robot[:2], target[:2])
        self.assertAlmostEqual(robot[2], HEIGHT)
        self.assertFalse(reached_goal_support(graph, robot, target, HEIGHT))
        self.assertTrue(reached_goal_support(graph, target, target, HEIGHT))

        goal, _, failure = select_goal_field(
            graph, (target,), start_node=field.goal_node, body_height=HEIGHT
        )
        self.assertIsNone(goal)
        self.assertEqual(failure, "no_goal_progress")
        self.assertTrue(can_attach(graph, robot, target, HEIGHT, stationary=True))
        self.assertFalse(can_attach(graph, robot, target, HEIGHT))

    def test_blocked_direct_path_detours_for_an_outside_goal(self):
        ground = np.zeros((1, 10, 10))
        cost = np.full_like(ground, 0.1)
        cost[:, 5, 2:8] = 0.99
        target = np.array([1.15, 0.5, HEIGHT])
        graph = make_graph(ground, cost)
        start = graph.match_column([0.3, 0.5, 0.0])
        field = build_goal_field(graph, target, body_height=HEIGHT, start_node=start)
        nodes = trace(field, start)
        np.testing.assert_allclose(graph.xyz[nodes[-1]], [0.9, 0.5, 0.0])
        crossing = graph.cells[nodes, 1] == 5
        self.assertTrue(crossing.any())
        self.assertTrue(((graph.cells[nodes, 2][crossing] < 2) | (graph.cells[nodes, 2][crossing] >= 8)).all())
        self.assertFalse(reached_goal_support(graph, graph.xyz[nodes[-1]] + [0, 0, HEIGHT], target, HEIGHT))

        rolled = SupportGraph(Tomogram(np.full_like(ground, 0.1), ground, np.array([0.5, 0.0]), 0.10, True))
        start = rolled.match_column([0.9, 0.5, 0.0])
        field = build_goal_field(rolled, target, body_height=HEIGHT, start_node=start)
        self.assertGreaterEqual(field.successor[start], 0)
        self.assertTrue(reached_goal_support(rolled, rolled.xyz[field.goal_node] + [0, 0, HEIGHT], target, HEIGHT))

    def test_route_targets_keep_order_and_skip_no_progress(self):
        graph = make_graph(np.zeros((1, 10, 10)))
        start = graph.match_column([0.3, 0.5, 0.0])
        outside = [1.25, 0.5, HEIGHT]
        inside = [0.6, 0.5, HEIGHT]
        field, target, failure = select_goal_field(
            graph,
            ([0.3, 0.5, HEIGHT + 0.6], outside, inside),
            start_node=start,
            body_height=HEIGHT,
        )
        self.assertIs(target, outside)
        self.assertIsNone(failure)
        np.testing.assert_allclose(graph.xyz[field.goal_node], [0.9, 0.5, 0.0])
        _, target, failure = select_goal_field(
            graph,
            (outside, inside),
            start_node=start,
            body_height=HEIGHT,
            accept=lambda candidate: candidate.goal_node != field.goal_node,
        )
        self.assertIs(target, inside)
        self.assertIsNone(failure)
