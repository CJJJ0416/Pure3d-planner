"""Focused contract checks. Backprop preflight does not update parameters."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from .config import Config, save
from .data import load_state
from .model import LightRouteStudent, training_loss
from .runtime import RoutePlanner
from .train import augment
from .waypoints import sample_waypoints, WaypointScheduler
from . import DATA_TYPE
from .network import tensor_input


class WaypointChecks(unittest.TestCase):
    def test_short_tail_is_merged(self):
        xyz = np.c_[np.linspace(0, 10.2, 205), np.zeros((205, 2))]
        result = sample_waypoints(xyz)
        self.assertTrue((result['interval_arc'] >= 3.-1e-6).all())
        self.assertTrue((result['interval_chord'] >= 3.-1e-6).all())
        np.testing.assert_allclose(result['xyz'][-1], xyz[-1])

    def test_bends_require_chord_as_well_as_arc(self):
        p = np.c_[np.linspace(0, 6, 121), np.sin(np.linspace(0, np.pi, 121))*2, np.linspace(0, 1.2, 121)]
        result = sample_waypoints(p)
        self.assertTrue((result['interval_chord'] >= 3.-1e-6).all())

    def test_too_short_route_is_not_a_new_goal(self):
        with self.assertRaises(ValueError):
            sample_waypoints(np.array([[0., 0., 0.], [2.9, 0., 0.]]))

    def test_scheduler_uses_actual_layer_and_pose(self):
        manager = WaypointScheduler(np.array([[0., 0., .32], [3., 0., .32], [6., 0., 1.32]]))
        self.assertFalse(manager.update([2., 0., .32]))
        self.assertTrue(manager.update([2.6, 0., .32]))
        self.assertFalse(manager.update([6., 0., .32]))
        self.assertTrue(manager.update([5.7, 0., 1.32]))
        self.assertTrue(manager.done)


def preflight(dataset, output):
    torch.set_num_threads(1); torch.manual_seed(Config().seed)
    result = unittest.TestResult(); unittest.defaultTestLoader.loadTestsFromTestCase(WaypointChecks).run(result)
    if not result.wasSuccessful():
        raise AssertionError(str(result.errors+result.failures))
    root = Path(dataset); manifest = json.loads((root/'manifest.json').read_text())
    if not manifest['complete'] or manifest['type'] != DATA_TYPE:
        raise ValueError('Complete the data preview before model preflight')
    row = next(r for r in manifest['windows'] if r['kind'] == 'down')
    raw = load_state(root, row); model = LightRouteStudent(); before = {k: p.detach().clone() for k, p in model.named_parameters()}
    loss, parts, _ = training_loss(model, raw)
    loss.backward()
    if not torch.isfinite(loss) or not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
        raise AssertionError('Non-finite route/value gradients')
    if not all(torch.equal(before[k], p) for k, p in model.named_parameters()):
        raise AssertionError('Preflight must not perform an optimizer step')
    planner = RoutePlanner(model)
    with patch('planner.costnav_mpc.learning.light_route_distill.graph.teacher_candidates', side_effect=AssertionError('Teacher called during student inference')):
        first = planner.plan(raw, raw['goal_xyz'], 'same_version')
        second = planner.plan(raw, raw['goal_xyz']+[0., 0., .2], 'same_version')
        if planner.encodes != 1:
            raise AssertionError('Goal-only update re-encoded the map')
        third = planner.plan(raw, raw['goal_xyz'], 'new_version')
        if planner.encodes != 2:
            raise AssertionError('New map version did not replace the encoding')
        encodes = planner.encodes
        planner.plan(raw, raw['goal_xyz'], 'new_version', body_xyz=raw['body_xyz']+[.02, 0., 0.])
        if planner.encodes != encodes:
            raise AssertionError('Odometry-only update re-encoded the map')
        poisoned = dict(raw, final_goal_xyz=np.array([999., -999., 999.]), motion=np.array([10., -10., 3., 4.]))
        invariant = planner.plan(poisoned, raw['goal_xyz'], 'new_version')
        if invariant.route_nodes != third.route_nodes or not np.array_equal(invariant.predicted_q, third.predicted_q):
            raise AssertionError('Final-goal or velocity metadata leaked into inference')
        inputs = tensor_input(poisoned)
        if any(k in inputs for k in ('motion', 'final_goal_xyz', 'node_value', 'route_q', 'teacher_q')):
            raise AssertionError('Privileged fields forwarded as student features')
        encoded = planner.encoded; end = int(raw['route_nodes'][int(raw['selected']), raw['route_length'][int(raw['selected'])]-1])
        goal = torch.as_tensor(raw['goal_xyz'])
        a = model.score(encoded, [[int(raw['start_node']), end], [end]], int(raw['start_node']), goal)
        if not torch.equal(a['log_remaining'][0], a['log_remaining'][1]):
            raise AssertionError('Remaining value depends on prefix paid cost')
        base = model.query_value(encoded, [end], goal)
        moved = model.query_value(dict(encoded, body_xyz=torch.tensor([99., 99., 99.])), [end], goal)
        if not torch.equal(base, moved):
            raise AssertionError('Remaining value depends on current odometry')
        if hasattr(model, 'stop'):
            raise AssertionError('Unrestricted END/STOP head is still present')
    g_edges = set(map(tuple, raw['valid_edges'].T.tolist()))
    for plan in (first, second, third):
        for path in plan.route_nodes:
            if len(path) != len(set(path)) or any((a, b) not in g_edges for a, b in zip(path[:-1], path[1:])):
                raise AssertionError('Student generated a loop or illegal edge')
    raised = planner.plan(raw, raw['start_xyz']+[0., 0., 3.], 'new_version')
    if raised.reason == 'local_goal_reached':
        raise AssertionError('Same XY on another floor falsely marked reached')
    changed = augment(raw, np.random.default_rng(9))
    np.testing.assert_allclose(changed['node_xyz'][:, 2], raw['node_xyz'][:, 2])
    a = raw['route_nodes'][int(raw['selected']), :raw['route_length'][int(raw['selected'])]]
    original = np.linalg.norm(np.diff(raw['node_xyz'][a], axis=0), axis=1)
    rotated = np.linalg.norm(np.diff(changed['node_xyz'][a], axis=0), axis=1)
    np.testing.assert_allclose(original, rotated, atol=5e-6)
    auxiliary_parts = None
    if manifest.get('aux_windows'):
        aux = load_state(root, manifest['aux_windows'][0]); aux_loss, aux_parts, _ = training_loss(model, aux)
        auxiliary_parts = {k: float(v.detach()) for k, v in aux_parts.items()}
        if any(abs(auxiliary_parts[k]) > 1e-8 for k in ('preference', 'value', 'ranking')) or not torch.isfinite(aux_loss):
            raise AssertionError('Strong value/ranking loss was applied to an auxiliary state')
    report = dict(passed=True, waypoint_tests=result.testsRun, finite_backward=True, parameters_updated=False,
                  teacher_called_in_student_inference=False, illegal_edges=0, map_cache_reuse=True,
                  final_goal_metadata_invariant=True, velocity_metadata_invariant=True, privileged_features_absent=True,
                  value_prefix_invariant=True, value_odometry_invariant=True, unrestricted_END_removed=True,
                  ego_only_update_keeps_map_cache=True, auxiliary_masks_verified=auxiliary_parts is not None,
                  auxiliary_loss_parts=auxiliary_parts, wrong_floor_arrival_rejected=True,
                  gravity_preserving_rotation=True, model_parameters=sum(p.numel() for p in model.parameters()),
                  loss=float(loss.detach()), loss_parts={k: float(v.detach()) for k, v in parts.items()},
                  untrained_forward_ms=first.timing_ms, untrained_cached_forward_ms=second.timing_ms,
                  training_started=False, tracking_or_gazebo_tested=False)
    save(output, report)
    return report
