"""Separate teacher-pool ranking from free student route generation."""
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .data import load_state
from .graph import graph_of, GlobalLabels
from .model import training_loss
from .runtime import RoutePlanner


@torch.no_grad()
def evaluate(model, root, rows, oracles=None, progress=None):
    model.eval(); device = next(model.parameters()).device
    planner = RoutePlanner(model); groups = defaultdict(list)
    loss_sum = 0.; teacher_correct = 0; free_correct = 0; illegal = 0; samples = []; times = []
    coverage = 0; selection_correct = 0; hard_success = []; phases = defaultdict(list)
    for index, row in enumerate(rows):
        raw = load_state(root, row); loss, _, forced = training_loss(model, raw, device)
        loss_sum += float(loss); valid = raw['score_valid']
        prediction = forced['q'].cpu().numpy(); ids = np.flatnonzero(valid)
        chosen = int(ids[np.argmin(prediction[ids])]); minimum = float(raw['route_q'][valid].min())
        teacher_correct += int(raw['route_q'][chosen] <= minimum+.05)
        plan = planner.plan(raw, raw['goal_xyz'], row['id']); g = graph_of(raw)
        remaining = raw['node_value']
        actual_pool = []
        for candidate in plan.route_nodes:
            if len(candidate) < 2 or not np.isfinite(remaining[candidate[-1]]):
                actual_pool.append(np.inf)
            else:
                actual_pool.append(float(sum(g[a, b] for a, b in zip(candidate[:-1], candidate[1:]))+remaining[candidate[-1]]))
        actual = None
        if plan.selected is not None:
            path = plan.route_nodes[plan.selected]
            if not all(g[a, b] > 0 for a, b in zip(path[:-1], path[1:])):
                illegal += 1
            actual = actual_pool[plan.selected] if np.isfinite(actual_pool[plan.selected]) else None
        good = actual is not None and actual <= minimum+.05
        free_correct += int(good)
        best_free = min(actual_pool, default=np.inf)
        coverage += int(best_free <= minimum+.05)
        selection_correct += int(actual is not None and actual <= best_free+.05)
        if row['initial_away']:
            hard_success.append(good)
        if row.get('pair_group'):
            groups[row['pair_group']].append(good)
        times.append(plan.timing_ms['total'])
        for key, value in plan.timing_ms.items():
            phases[key].append(value)
        samples.append(dict(id=row['id'], teacher_pool_rank_correct=bool(raw['route_q'][chosen] <= minimum+.05),
            free_route_near_teacher_pool=bool(good), actual_q=actual, teacher_pool_min_q=minimum,
            reason=plan.reason, selected=plan.selected, xyz=plan.path_xyz.tolist(),
            unique_routes=len({tuple(p) for p in plan.route_nodes}), timing_ms=plan.timing_ms))
        if progress is not None and ((index+1) % 10 == 0 or index+1 == len(rows)):
            progress(index+1, len(rows))
    pairs = [g for g in groups.values() if len(g) == 2]
    return dict(windows=len(rows), loss=loss_sum/max(1, len(rows)),
                teacher_pool_ranking_accuracy=teacher_correct/max(1, len(rows)),
                free_route_near_teacher_pool=free_correct/max(1, len(rows)),
                student_oracle_candidate_coverage=coverage/max(1, len(rows)),
                student_pool_selection_accuracy=selection_correct/max(1, len(rows)),
                hard_detour_route_accuracy=float(np.mean(hard_success)) if hard_success else None,
                paired_route_accuracy=sum(all(g) for g in pairs)/max(1, len(pairs)), height_groups=len(pairs),
                paired_metric_scope='both free prefixes within .05 of each goal-specific teacher pool minimum, not final floor arrival',
                illegal_edges=illegal, inference_p50_p95_ms=np.percentile(times, [50, 95]).tolist() if times else [],
                phase_p50_p95_p99_ms={k: np.percentile(v, [50, 95, 99]).tolist() for k, v in phases.items()},
                samples=samples, tracking_evaluated=False)


def make_oracles(root, manifest):
    source = Path(manifest['source_manifest']).parent
    cache = Path(manifest.get('gt_cache', Path(root)/'gt_cache'))
    return dict(base=GlobalLabels(manifest['maps']['base']['path'], cache/'base', source/'owner.npy'),
                independent_validation=GlobalLabels(manifest['maps']['validation']['path'], cache/'validation',
                                                    Path(root)/'validation_owner.npy'))


@torch.no_grad()
def rollout(model, raw, oracle, split, max_steps=80):
    """Graph-execution numerical diagnostic within the given observed snapshot.

    No speed or MPC is simulated. Leaving the snapshot is reported explicitly.
    """
    planner = RoutePlanner(model); current = int(raw['start_node']); history = [current]
    cost = 0.; visits = defaultdict(int); reason = 'step_limit'; records = []
    g = graph_of(raw)
    for step in range(max_steps):
        plan = planner.plan(raw, raw['goal_xyz'], 'fixed_snapshot', start_node=current, body_xyz=raw['node_xyz'][current])
        if plan.reason == 'local_goal_reached':
            reason = 'goal_reached'; break
        if plan.selected is None:
            reason = plan.reason; break
        path = plan.route_nodes[plan.selected]; p = raw['node_xyz'][path]
        arc = np.r_[0., np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
        at = min(len(path)-1, max(1, int(np.searchsorted(arc, .4))))
        segment = path[:at+1]
        history.extend(segment[1:]); cost += sum(float(g[a, b]) for a, b in zip(segment[:-1], segment[1:]))
        current = int(segment[-1]); visits[current] += 1
        records.append(dict(step=step, selected=plan.selected, current_node=current, reason=plan.reason,
                            remaining_xyz_error=float(np.linalg.norm(raw['node_xyz'][current]-raw['goal_xyz']))))
        if visits[current] >= 3:
            reason = 'revisit_stall'; break
    error = raw['node_xyz'][current]-raw['goal_xyz']
    if np.linalg.norm(error[:2]) <= model.cfg.local_goal_xy_tolerance and abs(error[2]) <= model.cfg.local_goal_z_tolerance:
        reason = 'goal_reached'
    illegal = sum(not (g[a, b] > 0) for a, b in zip(history[:-1], history[1:]))
    return dict(reason=reason, reached=reason == 'goal_reached', xyz=raw['node_xyz'][history].tolist(),
                cost=float(cost), illegal_edges=int(illegal), final_xyz_error=error.tolist(), decisions=records,
                scope='fixed-snapshot graph rollout, no tracking or speed evidence')


@torch.no_grad()
def evaluate_rollouts(model, root, rows, max_steps=40, progress=None):
    """Visible, connected local goals are the primary route-generation task."""
    samples = []
    for index, row in enumerate(rows):
        sample = dict(id=row['id'], kind=row['kind'], initial_away=bool(row['initial_away']),
                      **rollout(model, load_state(root, row), None, row['split'], max_steps=max_steps))
        samples.append(sample)
        if progress is not None:
            progress(index+1, len(rows))
    hard = [r for r in samples if r['initial_away']]
    return dict(windows=len(samples), local_goal_success_rate=sum(r['reached'] for r in samples)/max(1, len(samples)),
                hard_detour_windows=len(hard),
                hard_detour_goal_success_rate=sum(r['reached'] for r in hard)/len(hard) if hard else None,
                illegal_edges=sum(r['illegal_edges'] for r in samples), samples=samples,
                scope='visible local-goal graph rollout, no MPC or Gazebo evidence')


@torch.no_grad()
def evaluate_z_ablations(model, root, rows):
    """Remove only neural Z features. Physical graph and heights remain fixed."""
    previous = model.ablation; reports = {}
    try:
        for ablation in (None, 'goal_z', 'map_z'):
            model.ablation = ablation
            result = evaluate(model, root, rows)
            reports[ablation or 'full_xyz'] = {k: v for k, v in result.items() if k != 'samples'}
    finally:
        model.ablation = previous
    return dict(sample_ids=[r['id'] for r in rows], reports=reports,
                scope='same test subset, feature ablation only, graph and constraints unchanged')
