"""Balanced local-observable route data with certified difficult detours.

Long VST episodes define the goal schedule. Off-route query poses are real GT
nodes. No cost/height modifications, online cost predictions or control labels.
"""
from collections import Counter
import json
from pathlib import Path
import shutil
import sys
import zlib

import numpy as np

from common.planning.native_vst import native_log
from common.mapping.tomogram import Tomogram
from . import DATA_TYPE
from .config import Config, ROOT, save, sha
from .data import RAW_KEYS, build_record, load_state, local_raw
from .episodes import run_episode
from .graph import GlobalLabels, graph_of, keys
from .labels import local_values
from .progress import write_progress, bar

DEFAULT_SEED_DATASET = ROOT/'datasets/planner/light_route_long_20261125/pilot_v2'
KINDS = ('flat', 'detour', 'up', 'down', 'height_pair')


def targets(count):
    totals = dict(train=210, validation=45, test=45) if count == 300 else dict(train=4200, validation=900, test=900)
    result = {}
    for split, n in totals.items():
        values = [n//5, round(.3*n), n//5, n//5]
        values.append(n-sum(values)); result[split] = dict(zip(KINDS, values))
    return result


def identity(raw):
    return (*np.rint(np.r_[raw['start_xyz'], raw['goal_xyz']]*10000).astype(np.int64).tolist(),)


def raw_only(raw):
    return {k: np.array(raw[k], copy=True) for k in RAW_KEYS}


def hard_query_nodes(raw, rng, limit=12):
    """Mine a real shortest-path certificate before expensive full labeling."""
    value, goal, status = local_values(raw, raw['goal_xyz'])
    if status != 'local_connected':
        return []
    from scipy.sparse.csgraph import dijkstra
    graph = graph_of(raw)
    _, parent = dijkstra(graph.T.tocsr(), directed=True, indices=goal, return_predecessors=True)
    xyz = raw['node_xyz']; distance = np.linalg.norm(xyz-raw['goal_xyz'], axis=1)
    offset = np.linalg.norm(xyz-raw['start_xyz'], axis=1)
    candidates = np.flatnonzero(np.isfinite(value) & (distance >= .6) & (distance <= 4.)
        & (offset <= 1.8) & (raw['node_cost'] <= .300001))
    rng.shuffle(candidates); result = []
    for start in candidates[:1200]:
        current, arc, visited = int(start), 0., {int(start)}
        while arc < .4 and current != goal:
            following = int(parent[current])
            if following < 0 or following in visited:
                break
            arc += np.linalg.norm(xyz[following]-xyz[current]); current = following; visited.add(current)
        if arc >= .35 and distance[current] > distance[start]+.02 and value[start]-value[current] > .08:
            result.append(int(start))
            if len(result) >= limit:
                break
    return result


def prepare(output, seed_dataset=DEFAULT_SEED_DATASET, windows=300, reviewed_pilot=None, reviewed_sha=None):
    output, seed_dataset = Path(output).resolve(), Path(seed_dataset).resolve()
    cfg = Config()
    if windows not in (300, 6000):
        raise ValueError('Use the 300-state review or 6000-state main dataset')
    if (output/'manifest.json').exists():
        raise ValueError('Use a fresh output folder. Existing datasets are immutable.')
    if windows > 300:
        if reviewed_pilot is None or reviewed_sha is None or sha(reviewed_pilot) != reviewed_sha:
            raise ValueError('Review the exact revised 300-state manifest before expansion')
        pilot = json.loads(Path(reviewed_pilot).read_text())
        audit = json.loads((Path(reviewed_pilot).parent/'validation.json').read_text())
        if pilot['type'] != DATA_TYPE or pilot['actual_windows'] != 300 or not audit['passed'] or audit['manifest_sha256'] != reviewed_sha:
            raise ValueError('Reviewed pilot type/count/audit mismatch')
    source = json.loads((seed_dataset/'manifest.json').read_text())
    if not source['complete']:
        raise ValueError('Source long VST episode bank is incomplete')
    if windows > 300 and source['maps'] != pilot['maps']:
        raise ValueError('GT map identity differs from the reviewed pilot')
    output.mkdir(parents=True, exist_ok=True); (output/'states').mkdir(exist_ok=True)
    shutil.copyfile(seed_dataset/'validation_owner.npy', output/'validation_owner.npy')
    source_gt = Path(source['source_manifest']).parent
    contexts = {}
    for role, map_key, owner_path in [('base', 'base', source_gt/'owner.npy'),
                                     ('independent_validation', 'validation', output/'validation_owner.npy')]:
        tomo = Tomogram.read(source['maps'][map_key]['path']); owner = np.load(owner_path)
        oracle = GlobalLabels(source['maps'][map_key]['path'], Path(source['gt_cache'])/map_key, owner_path)
        contexts[role] = dict(tomo=tomo, owner=owner, oracle=oracle)
    report = dict(type=DATA_TYPE, config=cfg.record(), stage='revised_pilot_review' if windows == 300 else 'full_main_data',
        complete=False, training_started=False, approval_required_before_training=True,
        source_manifest=source['source_manifest'], seed_episode_manifest=str(seed_dataset/'manifest.json'),
        seed_episode_manifest_sha256=sha(seed_dataset/'manifest.json'), maps=source['maps'], gt_cache=source['gt_cache'],
        frame='world', input_contract='local_map + body_XYZ/yaw + current_local_goal; no final_goal or velocities',
        teacher=dict(routes='recursive <=1m Dijkstra until budget/goal/physical boundary, <=8 directions',
                     main_value_scope='current observable GT crop', outside_value_scope='masked generation-only auxiliary'),
        cost_semantics=source['cost_semantics'], tracking='existing MPC unchanged',
        reviewed_pilot_sha256=reviewed_sha, episodes=[], windows=[], aux_windows=[], failures={},
        generator_sha256={p.name: sha(p) for p in Path(__file__).parent.glob('*.py')})
    rng = np.random.default_rng(cfg.seed); pools = {}; failures = Counter(); seen = set()
    def store(raw, stats, metadata, auxiliary=False):
        key = (metadata['split'], metadata['map_role'], *identity(raw))
        if key in seen:
            return None
        seen.add(key); index = len(report['aux_windows']) if auxiliary else len(report['windows'])
        file = f'states/{"aux" if auxiliary else "main"}_{index:05d}.npz'
        if metadata.get('pair_group'):
            yaw_rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, zlib.crc32(metadata['pair_group'].encode())]))
            raw['body_yaw'] = np.float32(yaw_rng.uniform(-np.pi, np.pi))
        else:
            raw['body_yaw'] = np.float32(rng.uniform(-np.pi, np.pi))
        np.savez_compressed(output/file, **raw)
        row = {**metadata, **stats, 'id': index, 'file': file, 'sha256': sha(output/file), 'main': not auxiliary}
        report['aux_windows' if auxiliary else 'windows'].append(row)
        return row
    with native_log(output/'native_prepare.log'):
        # Re-run the full >=3m goal sequence with the revised teacher. This
        # distinguishes seed VST trajectories from this version's execution.
        pair_counts = Counter((e['split'], e.get('episode_pair_group')) for e in source['episodes']
                              if e['complete'] and e.get('episode_pair_group'))
        for source_ep in source['episodes']:
            if not source_ep['complete']:
                continue
            role, split = source_ep['map_role'], source_ep['split']; context = contexts[role]
            with np.load(source_ep['schedule_file']) as saved:
                schedule = {k: saved[k] for k in saved.files}
            number = len(report['episodes']); folder = output/f'episodes/{number:04d}'
            episode = run_episode(schedule, context['tomo'], context['owner'], context['oracle'], split,
                                  folder, cfg.seed+number)
            np.savez_compressed(folder/'schedule.npz', **schedule)
            ep = dict(source_ep, id=number, source_episode_id=source_ep['id'],
                file=str((folder/'episode.json').resolve()), schedule_file=str((folder/'schedule.npz').resolve()),
                complete=episode['complete'], reason=episode['reason'], states=len(episode['records']))
            report['episodes'].append(ep)
            if not episode['complete']:
                failures[episode['reason']] += 1
            for record in episode['records']:
                with np.load(record['file']) as data:
                    raw = {k: np.array(data[k], copy=True) for k in data.files}
                meta = dict(split=split, kind=ep['kind'], connector=ep.get('connector'), map_role=role,
                    episode_id=number, source_route=ep['source_route'], episode_step=record['step'],
                    local_goal_index=record['local_goal_index'], pair_group=ep.get('episode_pair_group')
                        if record['step'] == 0 and pair_counts[(split, ep.get('episode_pair_group'))] == 2 else None,
                    sample_origin='recursive_teacher', episode_complete=episode['complete'])
                if bool(raw['score_supervised']):
                    pools.setdefault((split, ep['kind']), []).append((raw, record, meta))
                elif len(report['aux_windows']) < 1000:
                    store(raw, record, meta, auxiliary=True)
            write_progress(output/'progress.json', dict(report, failures=dict(failures)), 'teacher_rollout',
                number+1, sum(e['complete'] for e in source['episodes']), '教师长路线',
                bars=dict(teacher=bar(number+1, sum(e['complete'] for e in source['episodes']), '教师长路线'),
                          data=bar(len(report['windows']), windows, '主样本准备'), training=bar(0, 30, '训练轮次')))
            print(json.dumps(dict(event='recursive_teacher', episode=number, split=split, reason=episode['reason'],
                                  states=len(episode['records']))), file=sys.stderr, flush=True)
        # Fill initially-away quotas using real off-reference GT query poses.
        allocations = targets(windows); hard_rows = Counter(); height_rows = Counter()
        for split, kind_counts in allocations.items():
            count = sum(kind_counts.values()); hard_target = int(np.ceil(count*cfg.hard_fraction))
            height_target = int(np.ceil(count*cfg.height_fraction))
            for kind in KINDS:
                target = kind_counts[kind]; pool = pools.get((split, kind), [])
                rng.shuffle(pool)
                accepted = 0; hard_needed = max(0, hard_target-hard_rows[split]) if kind == 'detour' else 0
                # Hard examples are part of the detour quota, not duplicated
                # oversampling of the same few poses.
                for raw, stats, meta in pool:
                    if accepted >= min(target, hard_needed):
                        break
                    for node in hard_query_nodes(raw, rng, limit=24):
                        ctx = contexts[meta['map_role']]
                        try:
                            candidate = local_raw(ctx['tomo'], ctx['owner'], raw['node_xyz'][node],
                                                  ('train', 'validation', 'test').index(split))
                            value, _, status = local_values(dict(candidate, goal_xyz=raw['goal_xyz']), raw['goal_xyz'])
                            if status != 'local_connected':
                                continue
                            result, info = build_record(candidate, raw['goal_xyz'], None, split, rng)
                            if not info['initial_away']:
                                continue
                            result['final_goal_xyz'] = raw['final_goal_xyz'].copy()
                            result['next_xyz'] = result['start_xyz'].copy()
                            chosen = result['route_nodes'][int(result['selected']), :result['route_length'][int(result['selected'])]]
                            p = result['node_xyz'][chosen]; a = np.r_[0., np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
                            result['next_xyz'] = p[min(len(p)-1, max(1, int(np.searchsorted(a, cfg.commit_arc))))]
                            row = store(result, info, dict(meta, pair_group=None, sample_origin='off_route_GT_query'))
                            if row is not None:
                                accepted += 1; hard_rows[split] += 1
                                height_rows[split] += int(abs(info['goal_delta_z']) >= .15)
                        except ValueError as error:
                            failures[str(error)] += 1
                        if accepted >= min(target, hard_needed):
                            break
                # Prefer real height changes in the up/down buckets so the
                # actual feature distribution, not just episode names, meets quota.
                if kind in ('up', 'down', 'height_pair'):
                    pool.sort(key=lambda item: abs(item[1]['goal_delta_z']) < .15)
                for raw, stats, meta in pool:
                    if accepted >= target:
                        break
                    row = store(raw, stats, meta)
                    if row is not None:
                        accepted += 1; hard_rows[split] += int(stats['initial_away'])
                        height_rows[split] += int(abs(stats['goal_delta_z']) >= .15)
                # Additional off-route states are only used when genuine
                # recursive states do not cover a category's target count.
                for raw, stats, meta in pool:
                    if accepted >= target:
                        break
                    xyz = raw['node_xyz']; value, _, _ = local_values(raw, raw['goal_xyz'])
                    candidates = np.flatnonzero(np.isfinite(value) & (np.linalg.norm(xyz-raw['start_xyz'], axis=1) <= 1.8)
                        & (np.linalg.norm(xyz-raw['goal_xyz'], axis=1) > .6))
                    rng.shuffle(candidates)
                    for node in candidates[:80]:
                        ctx = contexts[meta['map_role']]
                        try:
                            candidate = local_raw(ctx['tomo'], ctx['owner'], xyz[node], ('train', 'validation', 'test').index(split))
                            result, info = build_record(candidate, raw['goal_xyz'], None, split, rng)
                            result['final_goal_xyz'] = raw['final_goal_xyz'].copy()
                            row = store(result, info, dict(meta, pair_group=None, sample_origin='off_route_GT_query'))
                            if row is not None:
                                accepted += 1; hard_rows[split] += int(info['initial_away'])
                                height_rows[split] += int(abs(info['goal_delta_z']) >= .15)
                        except ValueError as error:
                            failures[str(error)] += 1
                        if accepted >= target:
                            break
                write_progress(output/'progress.json', dict(report, failures=dict(failures)), 'sample_construction',
                    len(report['windows']), windows, '主样本准备',
                    bars=dict(teacher=bar(len(report['episodes']), len(report['episodes']), '教师长路线'),
                              data=bar(len(report['windows']), windows, '主样本准备'), training=bar(0, 30, '训练轮次')))
                print(json.dumps(dict(event='main_category', split=split, kind=kind, count=accepted, target=target,
                    hard=hard_rows[split], height=height_rows[split])), file=sys.stderr, flush=True)
                if accepted != target:
                    save(output/'incomplete.json', dict(report, failures=dict(failures)))
                    raise RuntimeError(f'Insufficient genuine GT states: {split}/{kind}: {accepted}/{target}')
            if hard_rows[split] < hard_target or height_rows[split] < height_target:
                save(output/'incomplete.json', dict(report, failures=dict(failures)))
                raise RuntimeError(f'Unmet coverage for {split}: hard={hard_rows[split]}/{hard_target}, height={height_rows[split]}/{height_target}')
    report.update(complete=True, actual_windows=len(report['windows']), auxiliary_windows=len(report['aux_windows']),
                  counts=dict(Counter(r['split'] for r in report['windows'])), failures=dict(failures),
                  total_teacher_states=sum(r['states'] for r in report['episodes']),
                  completed_episodes=sum(r['complete'] for r in report['episodes']))
    save(output/'manifest.json', report)
    write_progress(output/'progress.json', report, 'data_review', len(report['windows']), windows,
        '主样本准备', 'awaiting_data_review', bars=dict(data=bar(len(report['windows']), windows, '主样本准备'),
        training=bar(0, 30, '训练轮次（等待数据检查）')))
    return report
