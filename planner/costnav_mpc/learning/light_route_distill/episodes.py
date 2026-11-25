"""VST long routes -> >=3m goals -> recursively relabel actual forward states."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys

import numpy as np

from common.planning.native_vst import native_log
from common.mapping.tomogram import Tomogram
from . import DATA_TYPE
from .config import Config, DEFAULT_SOURCE, save, sha
from .data import local_raw, build_record, validation_context
from .graph import GlobalLabels
from .waypoints import sample_waypoints, WaypointScheduler


def schedule_route(bank, row, oracle, split):
    with np.load(Path(bank)/row['file']) as data:
        physical = data['physical_xyz']; good = data['valid_samples'].astype(bool)
        gpmp = data['gpmp_xyz']
    points = [np.asarray(row['body_start'])]
    points.extend(physical[good]); points.append(np.asarray(row['body_goal']))
    ids = [oracle.match_goal(p) for p in points]
    ids = np.asarray(ids, np.int64)
    if ids[0] < 0 or ids[-1] < 0:
        raise ValueError('VST_endpoint_not_a_GT_low_cost_body_reference')
    ids = ids[ids >= 0]
    ids = ids[np.r_[True, ids[1:] != ids[:-1]]]
    actual = oracle.xyz[ids]
    schedule = sample_waypoints(actual, Config().local_goal_interval)
    if len(schedule['xyz']) < 3:
        raise ValueError('Need_at_least_two_3m_local_goal_intervals')
    # Verify consecutive scheduled goals on the real complete GT graph. The
    # smoothed VST curve is a schedule, never a student route imitation target.
    for a, b in zip(schedule['xyz'][:-1], schedule['xyz'][1:]):
        remaining, _ = oracle.remaining(b, split)
        start = oracle.match_goal(a)
        if start < 0 or not np.isfinite(remaining[start]):
            raise ValueError('VST_local_goal_disconnected_in_GT')
    return dict(**schedule, gpmp_xyz=gpmp, physical_schedule_xyz=actual)


def run_episode(schedule, tomo, owner, oracle, split, directory, seed, student=None, max_steps=240):
    """Execute <=.4m of an actual legal chain and then rebuild/relabel.

    This is a topology rollout. The MPC tracker, velocities and Gazebo are not
    simulated. A student rollout is relabeled by the same teacher on its own
    visited positions, without snapping back to the VST reference trajectory.
    """
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    scheduler = WaypointScheduler(schedule['xyz'])
    current = schedule['xyz'][0].copy(); final = schedule['xyz'][-1].copy()
    history = [current.tolist()]; transitions = []; records = []; visits = Counter()
    rng = np.random.default_rng(seed); reason = 'step_limit'; owner_index = ('train', 'validation', 'test').index(split)
    for step in range(max_steps):
        if scheduler.update(current):
            transitions.append(dict(step=step, reached_local_goal=scheduler.index-1, actual_xyz=current.tolist()))
        if scheduler.done:
            reason = 'all_local_goals_reached'; break
        goal = scheduler.goal
        try:
            raw = local_raw(tomo, owner, current, owner_index)
            arrays, stats = build_record(raw, goal, oracle, split, rng)
        except ValueError as error:
            reason = 'teacher_failure:'+str(error); break
        arrays['final_goal_xyz'] = final.copy()
        arrays['body_yaw'] = np.float32(0.)
        chosen = int(arrays['selected']); path = arrays['route_nodes'][chosen, :arrays['route_length'][chosen]].tolist()
        student_failed = False
        if student is not None:
            plan = student.plan(arrays, goal, ('rollout', step))
            if plan.selected is None:
                student_failed = True; path = [int(raw['start_node'])]
            else:
                path = plan.route_nodes[plan.selected]
        p = arrays['node_xyz'][path]; arc = np.r_[0., np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
        at = min(len(path)-1, max(1, int(np.searchsorted(arc, Config().commit_arc))))
        next_position = p[at].copy()
        arrays.update(next_xyz=next_position, local_goal_index=np.int32(scheduler.index), episode_step=np.int32(step))
        file = directory/f'state_{step:04d}.npz'; np.savez_compressed(file, **arrays)
        records.append(dict(file=str(file.resolve()), sha256=sha(file), step=step, local_goal_index=scheduler.index,
                            goal_xyz=goal.tolist(), final_goal_xyz=final.tolist(), **stats))
        history.extend(p[1:at+1].tolist()); current = next_position
        if student_failed:
            reason = 'student_no_legal_prefix'; break
        key = (scheduler.index, *np.rint(current*10000).astype(int).tolist()); visits[key] += 1
        if visits[key] >= 3:
            reason = 'revisit_stall'; break
    report = dict(complete=reason == 'all_local_goals_reached', reason=reason, records=records,
                  executed_xyz=history, transitions=transitions, local_goals=schedule['xyz'].tolist(),
                  interval_arc=schedule['interval_arc'].tolist(), interval_chord=schedule['interval_chord'].tolist(),
                  final_goal_xyz=final.tolist(), minimum_interval_m=Config().local_goal_interval,
                  state_source='recursive physical-graph positions, not Gazebo odometry',
                  route_source='Light short-Dijkstra/GT-scored teacher' if student is None else 'student rollout with teacher relabeling',
                  tracking_evaluated=False)
    save(directory/'episode.json', report)
    return report


def _banks(root, source, split):
    if split == 'validation':
        banks = [root/'validation_long_routes', root/'validation_routes']
        if (root/'validation_long_routes_full/routes.json').exists():
            banks.insert(0, root/'validation_long_routes_full')
        return banks
    banks = [root/'base_long_routes', source]
    if (root/'base_long_routes_full/routes.json').exists():
        banks.insert(0, root/'base_long_routes_full')
    return banks


def prepare(output, bank_root, validation_map, validation_scene, cache_root, source=DEFAULT_SOURCE,
            windows=300, reviewed_pilot=None, reviewed_sha=None):
    output, bank_root, source, cache_root = map(lambda p: Path(p).resolve(), (output, bank_root, source, cache_root))
    if windows not in (300, 6000):
        raise ValueError('Prepare 300 review states or 6000 full states')
    if (output/'manifest.json').exists():
        raise ValueError('Use a fresh output folder')
    if windows > 300:
        if reviewed_pilot is None or reviewed_sha is None or sha(reviewed_pilot) != reviewed_sha:
            raise ValueError('Review the exact pilot manifest before expanding')
        pilot = json.loads(Path(reviewed_pilot).read_text())
        checked = json.loads((Path(reviewed_pilot).parent/'validation.json').read_text())
        if (pilot['type'] != DATA_TYPE or not pilot['complete'] or pilot['actual_windows'] != 300 or not checked['passed']
                or checked['manifest_sha256'] != reviewed_sha):
            raise ValueError('Reviewed long-route pilot is incomplete or changed')
    output.mkdir(parents=True, exist_ok=True)
    source_manifest = json.loads((source/'manifest.json').read_text())
    base_map = Path(source_manifest['map']); base_tomo = Tomogram.read(base_map)
    base_owner = np.load(source/'owner.npy')
    cfg = Config(); rng = np.random.default_rng(cfg.seed)
    report = dict(type=DATA_TYPE, config=cfg.record(), stage='pilot_review' if windows == 300 else 'full_data',
        complete=False, training_started=False, approval_required_before_training=True,
        source_manifest=str(source/'manifest.json'), source_sha256=sha(source/'manifest.json'),
        maps=dict(base=dict(path=str(base_map), sha256=sha(base_map)),
                  validation=dict(path=str(Path(validation_map).resolve()), sha256=sha(validation_map))),
        gt_cache=str(cache_root), frame='world', tracking='existing MPC unchanged, no new solver or control losses',
        goal_condition='current >=3m VST local goal plus original final goal XYZ',
        vst_usage='long-route state/goal schedule only, no GPMP path or velocity imitation loss',
        teacher=dict(routes='3 recursive <=1m Dijkstra stages, at most 8 diverse legal complete prefixes',
                     score='actual prefix passage cost + global GT remaining passage cost to current local goal',
                     global_GT_is_student_input=False),
        cost_semantics=dict(gt_gate_inclusive=.3, native_gate=15., scale=50., online_used=False),
        reviewed_pilot_sha256=reviewed_sha, windows=[], episodes=[], failures={}, attempts=0,
        generator_sha256={p.name: sha(p) for p in Path(__file__).parent.glob('*.py')})
    if windows > 300 and pilot['maps'] != report['maps']:
        raise ValueError('Expanded data must use the reviewed pilot GT map identities')
    targets = dict(train=dict(flat=40, detour=40, up=40, down=40, height_pair=50),
                   validation=dict(flat=8, detour=8, up=8, down=8, height_pair=12),
                   test=dict(flat=8, detour=8, up=8, down=8, height_pair=14)) if windows == 300 else {
                       s: dict(flat=n//5, detour=n//5, up=n//5, down=n//5, height_pair=n//5)
                       for s, n in [('train', 4200), ('validation', 900), ('test', 900)]}
    failures = Counter()
    with native_log(output/'native_rollouts.log'):
        base = GlobalLabels(base_map, cache_root/'base', source/'owner.npy')
        vtomo, vscene, vowner, validation, _ = validation_context(validation_map, validation_scene, output, cache_root)
        for split, kinds in targets.items():
            oracle = validation if split == 'validation' else base
            tomo, owner = (vtomo, vowner) if split == 'validation' else (base_tomo, base_owner)
            pool = []
            for bank in _banks(bank_root, source, split):
                saved = json.loads((bank/'routes.json').read_text())
                if not saved.get('complete'):
                    raise ValueError(f'Native VST route bank incomplete: {bank}')
                for row in saved['routes']:
                    if split != 'validation' and row['split'] != split:
                        continue
                    if row.get('connector') and 'spiral' in row['connector']:
                        continue
                    if row['length_m'] >= 6.:
                        pool.append((bank, row))
            for kind, target in kinds.items():
                choices = [(b, r) for b, r in pool if r['kind'] == kind]
                rng.shuffle(choices)
                if kind == 'height_pair':
                    groups = defaultdict(list)
                    for bank, row in choices:
                        groups[(str(bank), row['pair_group'])].append((bank, row))
                    batches = [p for p in groups.values() if len(p) == 2]
                else:
                    batches = [[choice] for choice in choices]
                accepted = 0
                for batch in batches:
                    if accepted >= target:
                        break
                    completed = []
                    for bank, row in batch:
                        number = len(report['episodes']); directory = output/f'episodes/{number:04d}'
                        report['attempts'] += 1
                        try:
                            schedule = schedule_route(bank, row, oracle, split)
                            episode = run_episode(schedule, tomo, owner, oracle, split, directory, cfg.seed+number)
                            np.savez_compressed(directory/'schedule.npz', **schedule)
                            info = dict(id=number, split=split, kind=kind, connector=row.get('connector'),
                                episode_pair_group=row.get('pair_group'), source_bank=str(bank), source_route=row['id'],
                                source_route_sha256=sha(bank/row['file']), file=str((directory/'episode.json').resolve()),
                                schedule_file=str((directory/'schedule.npz').resolve()), complete=episode['complete'],
                                reason=episode['reason'], states=len(episode['records']),
                                map_role='independent_validation' if split == 'validation' else 'base')
                            report['episodes'].append(info)
                            if not episode['complete']:
                                failures[episode['reason']] += 1
                            else:
                                completed.append((info, episode))
                        except ValueError as error:
                            failures[str(error)] += 1
                    if len(completed) != len(batch):
                        continue
                    available = []
                    for info, episode in completed:
                        for record in episode['records']:
                            available.append(dict(record, split=split, kind=kind, episode_id=info['id'],
                                connector=info['connector'], episode_pair_group=info['episode_pair_group'],
                                pair_group=info['episode_pair_group'] if record['step'] == 0 else None,
                                map_role=info['map_role'], source_route=info['source_route']))
                    count = min(target-accepted, len(available))
                    mandatory = [i for i, r in enumerate(available) if r['step'] == 0]
                    if count < len(mandatory):
                        continue
                    selected = list(dict.fromkeys(mandatory+np.linspace(0, len(available)-1, count, dtype=int).tolist()))
                    selected = selected[:count]
                    for i in selected:
                        record = available[i]; record['id'] = len(report['windows'])
                        record['file'] = str(Path(record['file']).relative_to(output))
                        report['windows'].append(record); accepted += 1
                    report['failures'] = dict(failures)
                    save(output/'progress.json', report)
                    print(json.dumps(dict(split=split, kind=kind, states=accepted, target=target,
                                          attempted_episodes=report['attempts'])), file=sys.stderr, flush=True)
                if accepted != target:
                    report.update(failures=dict(failures), incomplete_category=f'{split}/{kind}', actual_windows=len(report['windows']))
                    save(output/'manifest.json', report)
                    raise RuntimeError(f'Not enough completed recursive VST episodes: {split}/{kind}: {accepted}/{target}')
    report.update(complete=True, actual_windows=len(report['windows']), failures=dict(failures),
                  counts=dict(Counter(r['split'] for r in report['windows'])),
                  total_teacher_states=sum(e['states'] for e in report['episodes']),
                  completed_episodes=sum(e['complete'] for e in report['episodes']))
    save(output/'manifest.json', report)
    return report
