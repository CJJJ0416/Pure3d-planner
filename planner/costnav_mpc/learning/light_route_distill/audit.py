"""Audit the v2 local-only data and all strong/weak supervision masks."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from . import DATA_TYPE
from .config import Config, sha, save
from .data import load_state
from .graph import graph_of, keys
from .labels import local_values


def validate(root):
    root = Path(root); manifest = json.loads((root/'manifest.json').read_text())
    errors = []; totals = Counter(); per_split = defaultdict(Counter); seen = defaultdict(set); regrets = []
    pairs = defaultdict(list); cleaned_groups=defaultdict(list); near_pairs=0
    if manifest['type'] != DATA_TYPE or not manifest['complete']:
        errors.append('wrong_or_incomplete_contract')
    if manifest['maps']['base']['sha256'] == manifest['maps']['validation']['sha256']:
        errors.append('validation_scene_not_independent')
    for row in manifest['windows']+manifest.get('aux_windows', []):
        raw = load_state(root, row); graph = graph_of(raw); xyz = raw['node_xyz']; start = int(raw['start_node'])
        if sha(root/row['file']) != row['sha256']:
            errors.append(f'file_hash:{row["file"]}')
        if not np.array_equal(xyz[start], raw['start_xyz']):
            errors.append(f'physical_start:{row["file"]}')
        if not np.isfinite(raw['body_xyz']).all() or raw['body_xyz'].shape != (3,):
            errors.append(f'body_pose:{row["file"]}')
        if 'motion' in raw:
            errors.append(f'legacy_velocity_input:{row["file"]}')
        local, goal_node, status = local_values(raw, raw['goal_xyz'])
        main = bool(row['main'])
        if main:
            totals['main'] += 1; per_split[row['split']]['states'] += 1
            if status != 'local_connected' or not bool(raw['score_supervised']):
                errors.append(f'unobservable_strong_target:{row["file"]}')
            valid = raw['value_query_valid']; nodes = raw['value_query_nodes']
            if not valid.any() or not np.isfinite(raw['value_query_target'][valid]).all():
                errors.append(f'invalid_value_mask:{row["file"]}')
            elif not np.allclose(raw['value_query_target'][valid], local[nodes[valid]], atol=1e-4, rtol=1e-5):
                errors.append(f'wrong_local_value:{row["file"]}')
            if goal_node not in nodes[valid] or start not in nodes[valid]:
                errors.append(f'missing_value_boundary:{row["file"]}')
            mask = raw['score_valid']; endpoints = np.array([p[n-1] if n else start for p, n in zip(raw['route_nodes'], raw['route_length'])])
            expected = raw['route_prefix_cost']+local[endpoints]
            if not np.allclose(raw['route_q'][mask], expected[mask], atol=1e-4, rtol=1e-5):
                errors.append(f'prefix_value_mismatch:{row["file"]}')
            if abs(raw['route_probability'].sum()-1.) > 1e-5:
                errors.append(f'route_probability:{row["file"]}')
            per_split[row['split']]['hard'] += int(row['initial_away'])
            per_split[row['split']]['height'] += int(abs(row['goal_delta_z']) >= .15)
            per_split[row['split']]['off_route'] += int(row['sample_origin'] == 'off_route_GT_query')
            regrets.append(row['pool_regret'])
            if manifest.get('stage')=='curated_600':
                dz=float(raw['goal_xyz'][2]-raw['start_xyz'][2])
                if ((row['kind']=='down' and dz>=-.15) or (row['kind']=='up' and dz<=.15)
                        or (row['kind']=='flat' and abs(dz)>.15) or (row['kind']=='height_pair' and abs(dz)<=.15)):
                    errors.append(f'curated_height_category:{row["file"]}')
                group=(row['split'],row['map_role'],*np.rint(raw['goal_xyz']*10000).astype(int).tolist())
                for other_start,other_ids in cleaned_groups[group]:
                    if np.linalg.norm(raw['start_xyz']-other_start)<=.20001:
                        a=set(map(tuple,raw['physical_id'].tolist()));b=set(map(tuple,other_ids.tolist()))
                        if len(a&b)/len(a|b)>=.9:near_pairs+=1
                cleaned_groups[group].append((raw['start_xyz'],raw['physical_id']))
        else:
            totals['auxiliary'] += 1
            if bool(raw['score_supervised']) or raw['score_valid'].any() or raw['value_query_valid'].any() or raw['route_probability'].any():
                errors.append(f'privileged_auxiliary_labels_not_masked:{row["file"]}')
        for chain, count, boundaries in zip(raw['route_nodes'], raw['route_length'], raw['route_segment_ends']):
            if not count:
                continue
            path = chain[:count]; p = xyz[path]; totals['routes'] += 1
            if path[0] != start or len(set(path.tolist())) != count or not all(graph[a, b] > 0 for a, b in zip(path[:-1], path[1:])):
                errors.append(f'illegal_chain:{row["file"]}')
            if raw['node_cost'][path].max() > .300001:
                errors.append(f'high_cost_chain:{row["file"]}')
            arc = np.r_[0., np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
            ends = boundaries[boundaries >= 0]
            if arc[-1] > 3.00001 or ends[0] != 0 or ends[-1] != count-1 or (np.diff(arc[ends]) > 1.00001).any():
                errors.append(f'invalid_segments:{row["file"]}')
            totals['multi_stage_routes'] += int(len(ends) >= 4)
            at_goal = np.linalg.norm(p[-1]-raw['goal_xyz']) <= Config().goal_tolerance+1e-5
            neighbors = graph.indices[graph.indptr[path[-1]]:graph.indptr[path[-1]+1]]
            unused = neighbors[~np.isin(neighbors, path)]
            if not at_goal and len(path) < Config().max_nodes and any(arc[-1]+np.linalg.norm(xyz[n]-p[-1]) <= 3.+1e-5 for n in unused):
                errors.append(f'premature_teacher_END:{row["file"]}')
        if main and row.get('pair_group'):
            pairs[(row['split'], row['pair_group'])].append(raw)
        map_key = 'validation' if row['map_role'] == 'independent_validation' else 'base'
        identity = manifest['maps'][map_key]['sha256']
        seen[row['split']].update((identity, *p) for p in keys(xyz).tolist())
    for split, count in per_split.items():
        if count['hard']/count['states']+1e-9 < Config().hard_fraction:
            errors.append(f'insufficient_hard_detours:{split}')
        if count['height']/count['states']+1e-9 < Config().height_fraction:
            errors.append(f'insufficient_actual_height_variation:{split}')
    if manifest.get('stage')=='curated_600':
        if near_pairs:errors.append('near_duplicate_tasks_remain')
        if totals['main']!=600 or {s:c['states'] for s,c in per_split.items()}!={'train':420,'validation':90,'test':90}:
            errors.append('curated_600_count_mismatch')
    for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
        if seen[a] & seen[b]:
            errors.append(f'physical_input_leak:{a}/{b}')
    incomplete_pairs = 0
    for _, group in pairs.items():
        if len(group) != 2:
            incomplete_pairs += 1
            continue
        a, b = group
        if not np.array_equal(a['final_goal_xyz'][:2], b['final_goal_xyz'][:2]) or abs(a['final_goal_xyz'][2]-b['final_goal_xyz'][2]) < .5:
            errors.append('invalid_final_goal_pair_metadata')
    interval_arc = []; interval_chord = []; completed = 0
    for row in manifest['episodes']:
        if not row['complete']:
            continue
        completed += 1; episode = json.loads(Path(row['file']).read_text()); goals = np.asarray(episode['local_goals'])
        interval_arc.extend(episode['interval_arc']); interval_chord.extend(episode['interval_chord'])
        if min(episode['interval_arc']) < 3.-1e-6 or min(episode['interval_chord']) < 3.-1e-6:
            errors.append(f'short_local_goal_interval:{row["id"]}')
        if len(episode['transitions']) != len(goals)-1:
            errors.append(f'missing_arrival_transition:{row["id"]}')
        for transition in episode['transitions']:
            d = np.asarray(transition['actual_xyz'])-goals[transition['reached_local_goal']]
            if np.linalg.norm(d[:2]) > .500001 or abs(d[2]) > .150001:
                errors.append(f'premature_goal_switch:{row["id"]}')
    result = dict(passed=not errors, errors=errors, manifest_sha256=sha(root/'manifest.json'), windows=totals['main'],
        auxiliary_windows=totals['auxiliary'], routes=totals['routes'], multi_stage_routes=totals['multi_stage_routes'],
        split_coverage={s: dict(c, hard_fraction=c['hard']/c['states'], height_fraction=c['height']/c['states']) for s, c in per_split.items()},
        illegal_edges=0 if not any('illegal_chain' in e for e in errors) else sum('illegal_chain' in e for e in errors),
        pool_regret_p50_p95=np.percentile(regrets, [50, 95]).tolist() if regrets else [],
        teacher_detour_coverage_ready=all(c['hard']/c['states'] >= Config().hard_fraction for c in per_split.values()),
        completed_recursive_episodes=completed, minimum_interval_arc=min(interval_arc, default=None),
        minimum_interval_chord=min(interval_chord, default=None), final_goal_pairs_metadata_only=len(pairs),
        incomplete_final_goal_pairs_not_used_as_neural_metric=incomplete_pairs,
        input_final_goal=False, input_velocity=False, training_started=False, tracker_modified=False,
        cleaning_checked=manifest.get('stage')=='curated_600',near_duplicate_pairs=near_pairs)
    save(root/'validation.json', result)
    return result
