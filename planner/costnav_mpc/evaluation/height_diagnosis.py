"""Read-only diagnosis of paired-height labels, features and graph search.

No optimizer, checkpoint selection, dataset rewrite or ROS publisher is used.
Feature masking is a diagnostic probe of the fixed checkpoint, not a new model.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.sparse.csgraph import dijkstra
import torch

from planner.costnav_mpc.learning.physical_field.config import Config
from planner.costnav_mpc.learning.layered_risk_value.model import LayeredRiskValue, SupportRef
from planner.costnav_mpc.learning.layered_risk_value.runtime import WindowDataset, to_device
from planner.costnav_mpc.learning.layered_risk_value.data import graph_of
from planner.costnav_mpc.learning.layered_risk_value.search import guided, exact


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    return value


def save(path, data):
    path.write_text(json.dumps(clean(data), indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def distribution(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    return dict(n=len(values), p0=float(values.min()), p50=float(np.median(values)),
                p95=float(np.percentile(values, 95)), p100=float(values.max())) if len(values) else dict(n=0)


def metadata_diagnostics(out, manifest, cases, groups, stage=2):
    pair_distribution={}
    for split in ('train','validation','test'):
        by_group=defaultdict(list)
        for row in manifest['windows']:
            if row['split']==split and row.get('pair_group'):by_group[row['pair_group']].append(row)
        differences=[]
        for pair in by_group.values():
            a,b=[np.asarray(row['goal_xyz'][stage]) for row in pair]
            differences.append((np.linalg.norm(a[:2]-b[:2]),abs(a[2]-b[2])))
        array=np.asarray(differences)
        pair_distribution[split]=dict(groups=len(array),local_xy_same=int((array[:,0]<.001).sum()),
            xy_separation_m=np.percentile(array[:,0],[0,50,100]).tolist(),
            z_separation_m=np.percentile(array[:,1],[0,50,100]).tolist())
    save(out/'goal_pair_distribution.json',pair_distribution)
    eligible={i for g in groups if g['eligible'] for i in g['ids']}
    interpretations={}
    for connector in ('all','F0_F1_straight_0','F1_F2_ramp_4'):
        selected=[c for c in cases if c['id'] in eligible and (connector=='all' or c['connector']==connector)]
        flat=lambda c:np.ptp(np.asarray(c['root_xyz'])[:,2])<.025
        wrong=[c for c in selected if not c['correct']]
        interpretations[connector]=dict(cases=len(selected),flat_root_neighbors=sum(flat(c) for c in selected),
            wrong_cases=len(wrong),wrong_flat_root_neighbors=sum(flat(c) for c in wrong))
    save(out/'root_height_interpretation.json',interpretations)


@torch.no_grad()
def head(model, encoded, nodes, goal, mode='normal'):
    refs = SupportRef(torch.stack((nodes, nodes), -1), encoded['xyz'].new_zeros(len(nodes)))
    h, relative = model._query(encoded, encoded['xyz'][nodes], refs)
    relative = relative.clone()
    goal_normalized = ((goal-encoded['anchor'])/encoded['scale']).clone()
    delta = ((goal-encoded['xyz'][nodes])/encoded['scale']).clone()
    if mode in ('goal_z_zero', 'all_z_zero'):
        goal_normalized[2] = 0
        delta[:, 2] = 0
    if mode == 'all_z_zero':
        relative[:, 2] = 0
    if mode == 'goal_xy_zero':
        goal_normalized[:2] = 0
        delta[:, :2] = 0
    embedding = model.goal_embedding(goal_normalized[None])[None]
    context, _ = model.goal_context(embedding, encoded['tokens'], encoded['tokens'],
                                   key_padding_mask=encoded.get('token_mask'), need_weights=False)
    output = model.value(torch.cat((h, context[0].expand(len(h), -1), relative, delta), -1))
    return torch.expm1(torch.nn.functional.softplus(output[:, 0])).cpu().numpy(), torch.sigmoid(output[:, 1]).cpu().numpy()


def route_record(graph, xyz, start, goal, estimate):
    path, info = guided(graph, start, goal, estimate)
    weight = float(sum(graph[a, b] for a, b in zip(path[:-1], path[1:]))) if info['reached'] else None
    return dict(status=info['status'], reached=info['reached'], expanded=info['expanded'],
                first_node=int(path[1]) if len(path) > 1 else None, cost=weight,
                node_chain=path.tolist(), xyz=xyz[path].tolist())


def supervision_audit(root, manifest):
    stats = defaultdict(Counter)
    for i, row in enumerate(manifest['windows']):
        with np.load(root/row['label_file']) as d:
            roots = d['prefix_path_nodes'][0]
            matches = np.flatnonzero(d['decision_nodes'] == roots)
            pairs = d['branch_pairs'][2, d['branch_pair_valid'][2]]
            root_pairs = 0
            if len(matches) and len(pairs):
                g = d['candidate_group']
                root_pairs = int(((g[pairs[:, 0]] == matches[0]) & (g[pairs[:, 1]] == matches[0])).sum())
            for key in (row['split'], row['split']+'/'+row['kind']):
                stats[key]['windows'] += 1
                stats[key]['ranking_pairs'] += len(pairs)
                stats[key]['root_pairs'] += root_pairs
                stats[key]['windows_no_root_pairs'] += int(root_pairs == 0)
        if (i+1) % 1000 == 0:
            print(json.dumps(dict(supervision_windows=i+1)), flush=True)
    return {k: dict(v, root_pair_fraction=v['root_pairs']/max(1, v['ranking_pairs'])) for k, v in stats.items()}


@torch.no_grad()
def diagnose(args):
    root, run, out = args.dataset.resolve(), args.run.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/'fields').mkdir()
    manifest = json.loads((root/'manifest.json').read_text())
    training = json.loads((run/'training.json').read_text())
    test = json.loads((run/'test.json').read_text())
    checkpoint = run/'best.pt'
    model_hash, data_hash = digest(checkpoint), digest(root/'manifest.json')
    if model_hash != test['checkpoint_sha256'] or data_hash != test['dataset_sha256']:
        raise ValueError('Use the already evaluated checkpoint and exact dataset')
    torch.set_num_threads(1)
    saved = torch.load(checkpoint, map_location=args.device, weights_only=True)
    model = LayeredRiskValue(Config(**saved['config'])).to(args.device).eval()
    model.load_state_dict(saved['model'], strict=True)
    stage = saved['stage']
    source = Path(manifest['source_manifest']).parent
    route_manifest = json.loads((source/'routes.json').read_text())
    native_routes = {r['id']: r for r in route_manifest['routes']}
    groups = defaultdict(list)
    for row in manifest['windows']:
        if row['split'] == 'test' and row.get('pair_group'):
            groups[row['pair_group']].append(row)
    cases, group_records = [], []
    audit = Counter()
    label_errors, q_errors, bellman_errors, weight_errors = [], [], [], []
    local_xy, final_xy, margins = [], [], []
    progress = dict(checkpoint_sha256=model_hash, dataset_sha256=data_hash,
                    training_started=False, production_changed=False)
    started = time.perf_counter()
    for index, (name, rows) in enumerate(groups.items()):
        if len(rows) != 2:
            raise ValueError('Broken paired data')
        dataset = WindowDataset(root, rows)
        cpu_a, cpu_b = dataset[0], dataset[1]
        same_input = all(torch.equal(cpu_a[k], cpu_b[k]) for k in
                         ('node_xyz', 'node_cost', 'edge_index', 'edge_valid', 'start_xyz', 'valid_edges', 'valid_weight', 'token_ids'))
        audit['identical_pair_maps'] += int(same_input)
        if not same_input:
            raise ValueError(f'{name}: paired map identity differs, cannot use a shared encoding')
        a, b = np.array(rows[0]['goal_xyz'][stage]), np.array(rows[1]['goal_xyz'][stage])
        final_a, final_b = [np.array(native_routes[r['source_route']]['body_goal']) for r in rows]
        local_xy.append(np.linalg.norm(a[:2]-b[:2]))
        final_xy.append(np.linalg.norm(final_a[:2]-final_b[:2]))
        d_a = to_device(cpu_a, args.device)
        encoded = model.encode_many([d_a])[0]
        flattened = dict(d_a)
        flattened['node_xyz'] = d_a['node_xyz'].clone()
        flattened['node_xyz'][:, 2] = d_a['start_xyz'][2]
        no_z_encoding = model.encode_many([flattened])[0]
        # Restore physical query identity after masking encoder features only.
        no_z_encoding['xyz'] = d_a['node_xyz']
        xyz = cpu_a['node_xyz'].numpy()
        graph = graph_of({k: v.numpy() for k, v in cpu_a.items()})
        start = int(cpu_a['start_node'])
        access = dijkstra(graph, indices=start, directed=True)
        all_ids = torch.arange(len(xyz), device=args.device)
        s, t = cpu_a['valid_edges'].numpy()
        expected_weight = np.linalg.norm(xyz[s]-xyz[t], axis=1)*(1+2*(cpu_a['node_cost'][s].numpy()+cpu_a['node_cost'][t].numpy()))
        weight_errors.append(float(np.max(np.abs(expected_weight-cpu_a['valid_weight'].numpy()))))
        reachable_columns = defaultdict(list)
        all_columns = defaultdict(list)
        for node, point in enumerate(xyz):
            if cpu_a['node_cost'][node] <= .3000001:
                key = tuple(np.rint(point[:2]*10).astype(int))
                all_columns[key].append(node)
                if np.isfinite(access[node]):
                    reachable_columns[key].append(node)
        strict_pairs = [(ns[i], ns[j]) for ns in all_columns.values()
                        for i in range(len(ns)) for j in range(i+1, len(ns)) if abs(xyz[ns[i], 2]-xyz[ns[j], 2]) >= .5]
        both_reachable = [(i, j) for i, j in strict_pairs if np.isfinite(access[i]) and np.isfinite(access[j])]
        audit['maps_with_same_xy_distinct_surfaces'] += int(bool(strict_pairs))
        audit['maps_with_same_xy_both_reachable'] += int(bool(both_reachable))
        targets, per_group = [], []
        for local_index, (cpu, row) in enumerate(zip((cpu_a, cpu_b), rows)):
            goal_id = int(cpu['goal_nodes'][stage])
            goal = cpu['goal_xyz'][stage].to(args.device)
            truth = cpu['node_value'][stage].numpy()
            exact_value = dijkstra(graph.T.tocsr(), indices=goal_id, directed=True) if goal_id>=0 else np.full(len(xyz),np.inf)
            finite = np.isfinite(exact_value)
            audit['value_finite_mask_mismatch'] += int(np.count_nonzero(finite != np.isfinite(truth)))
            label_errors.append(float(np.max(np.abs(exact_value[finite]-truth[finite]))) if finite.any() else 0.)
            non_goal = np.flatnonzero(finite & (np.arange(len(truth)) != goal_id))
            best = np.full(len(truth), np.inf)
            np.minimum.at(best, s, cpu['valid_weight'].numpy()+truth[t])
            bellman_errors.append(float(np.max(np.abs(best[non_goal]-truth[non_goal]))) if len(non_goal) else 0.)
            audit['goal_coordinate_mismatch'] += int(goal_id>=0 and not np.allclose(xyz[goal_id], cpu['goal_xyz'][stage].numpy(), atol=1e-5))
            audit['goal_above_cost_gate'] += int(goal_id>=0 and cpu['node_cost'][goal_id] > .3000001)
            audit['goal_unobserved'] += int(goal_id<0)
            neighbors = cpu['start_candidates'].numpy()
            weights = cpu['start_candidate_weight'].numpy()
            gt_q = weights+truth[neighbors]
            q_errors.append(float(np.max(np.abs(gt_q[np.isfinite(gt_q)]-(weights+cpu['start_candidate_value'][stage].numpy())[np.isfinite(gt_q)]))) if np.isfinite(gt_q).any() else 0.)
            target = set(neighbors[np.isfinite(gt_q) & (gt_q <= np.min(gt_q)+.05)].tolist())
            targets.append(target)
            pred_field, reach_field = head(model, encoded, all_ids, goal)
            pred_q = weights+pred_field[neighbors]
            chosen = int(neighbors[np.argmin(pred_q)])
            correct = chosen in target
            finite_neighbors = np.isfinite(gt_q)
            err = pred_field[neighbors][finite_neighbors]-truth[neighbors][finite_neighbors]
            next_nonoptimal = gt_q[gt_q > np.min(gt_q)+.05]
            margin = float(np.min(next_nonoptimal)-np.min(gt_q)) if len(next_nonoptimal) else None
            if margin is not None:
                margins.append(margin)
            modes = {}
            for mode in ('goal_z_zero', 'goal_xy_zero', 'all_z_zero'):
                field, _ = head(model, no_z_encoding if mode == 'all_z_zero' else encoded,
                                torch.tensor(neighbors, device=args.device), goal, mode)
                q = weights+field
                selected = int(neighbors[np.argmin(q)])
                modes[mode] = dict(selected=selected, correct=selected in target, q=q.tolist(),
                                   centered_q_change_rmse=float(np.sqrt(np.mean(((q-q.mean())-(pred_q-pred_q.mean()))**2))))
            derivatives = []
            for axis in range(3):
                offset = goal.new_zeros(3)
                offset[axis] = .1
                plus, _ = head(model, encoded, torch.tensor(neighbors, device=args.device), goal+offset)
                minus, _ = head(model, encoded, torch.tensor(neighbors, device=args.device), goal-offset)
                derivative = (plus-minus)/.2
                derivatives.append(float(np.linalg.norm(derivative-derivative.mean())))
            learned_route = route_record(graph, xyz, start, goal_id, pred_field)
            gt_route = route_record(graph, xyz, start, goal_id, exact_value)
            zero_route = route_record(graph, xyz, start, goal_id, np.zeros(len(xyz)))
            unlimited = route_record(graph, xyz, start, goal_id, pred_field) if learned_route['reached'] else None
            # A second budget is a search-only probe, never a production change.
            if not learned_route['reached']:
                p, info = guided(graph, start, goal_id, pred_field, budget=20*len(xyz))
                unlimited = dict(info, first_node=int(p[1]) if len(p)>1 else None,
                                 cost=float(sum(graph[a, b] for a, b in zip(p[:-1], p[1:]))) if info['reached'] else None)
            positive = np.isfinite(truth[start])
            native = native_routes[row['source_route']]
            all_pairs = cpu['branch_pairs'][stage, cpu['branch_pair_valid'][stage]].numpy()
            candidate = cpu['candidate_nodes'].numpy()
            q_gt = cpu['candidate_prefix'].numpy()+cpu['candidate_value'][stage].numpy()
            q_pred = cpu['candidate_prefix'].numpy()+pred_field[candidate]
            root_group_ids = np.flatnonzero(cpu['decision_nodes'].numpy() == start)
            pair_correct = ((q_gt[all_pairs[:, 0]]-q_gt[all_pairs[:, 1]])*(q_pred[all_pairs[:, 0]]-q_pred[all_pairs[:, 1]]) > 0) if len(all_pairs) else []
            root_mask = np.zeros(len(all_pairs), bool)
            if len(root_group_ids):
                cg = cpu['candidate_group'].numpy()
                root_mask = (cg[all_pairs[:, 0]] == root_group_ids[0]) & (cg[all_pairs[:, 1]] == root_group_ids[0])
            data = dict(id=row['id'], group=name, connector=row['connector'],
                        original_final_goal=native['body_goal'], native_route_file=str(source/native['file']),
                        start_xyz=cpu['start_xyz'].numpy(), local_goal=cpu['goal_xyz'][stage].numpy(),
                        goal_node=goal_id, goal_normalized=((goal-encoded['anchor'])/encoded['scale']).cpu().numpy(),
                        positive=bool(positive), target=sorted(target), chosen=chosen, correct=correct,
                        root_neighbors=neighbors, root_xyz=xyz[neighbors], gt_q=gt_q, pred_q=pred_q,
                        predicted_reachability=reach_field[neighbors], gt_optimal_value=float(truth[start]),
                        chosen_regret=float(gt_q[np.argmin(pred_q)]-np.min(gt_q)) if np.isfinite(np.min(gt_q)) else None,
                        nonoptimal_margin=margin, common_value_bias=float(np.mean(err)),
                        relative_q_rmse=float(np.sqrt(np.mean((err-err.mean())**2))),
                        feature_probes=modes, centered_score_derivative_per_m=derivatives,
                        ranking_pairs=len(all_pairs), ranking_correct=int(np.sum(pair_correct)),
                        root_ranking_pairs=int(root_mask.sum()), root_ranking_correct=int(np.sum(np.asarray(pair_correct)[root_mask])),
                        nn_search=learned_route, gt_search=gt_route, zero_search=zero_route,
                        enlarged_budget=unlimited, strict_same_xy_both_reachable=len(both_reachable))
            if strict_pairs:
                # Keep real physical goals. Missing local connectivity stays missing.
                candidates = both_reachable or [(i, j) for i, j in strict_pairs if np.isfinite(access[i]) or np.isfinite(access[j])] or strict_pairs
                i, j = min(candidates, key=lambda p:np.linalg.norm(xyz[list(p), :2].mean(0)-xyz[start, :2]))
                data['strict_same_xy_probe'] = dict(nodes=[i, j], xyz=xyz[[i, j]], local_reachable=[bool(np.isfinite(access[i])), bool(np.isfinite(access[j]))])
            np.savez_compressed(out/'fields'/f'{row["id"]}.npz', value=pred_field, reachable=reach_field)
            per_group.append(data)
            cases.append(data)
        eligible = all(c['positive'] for c in per_group) and abs(a[2]-b[2])>.05 and not (targets[0] & targets[1])
        group_records.append(dict(name=name, connector=rows[0]['connector'], ids=[r['id'] for r in rows],
             eligible=eligible, correct=all(c['correct'] for c in per_group), identical_map=same_input,
             final_xy_distance=final_xy[-1], local_xy_distance=local_xy[-1], local_z_difference=float(abs(a[2]-b[2])),
             regret_sum=sum(c['chosen_regret'] or 0 for c in per_group)))
        if (index+1)%10 == 0:
            save(out/'progress.json', dict(progress, groups=index+1, total=len(groups), elapsed_s=time.perf_counter()-started))
            print(json.dumps(dict(groups=index+1, total=len(groups))), flush=True)
    eligible = [g for g in group_records if g['eligible']]
    correct = sum(g['correct'] for g in eligible)
    assert len(eligible) == test['height_groups_evaluated']
    assert abs(correct/len(eligible)-test['height_group_accuracy']) < 1e-9, 'Fixed-weight inference did not reproduce the original result'
    by_id = {c['id']:c for c in cases}
    region = {}
    for name in sorted({g['connector'] for g in eligible}):
        gs = [g for g in eligible if g['connector']==name]
        region[name] = dict(groups=len(gs),correct=sum(g['correct'] for g in gs))
    probe_groups = {}
    for mode in ('goal_z_zero','goal_xy_zero','all_z_zero'):
        probe_groups[mode] = sum(all(by_id[i]['feature_probes'][mode]['correct'] for i in g['ids']) for g in eligible)/len(eligible)
    valid_cases = [c for c in cases if c['positive']]
    wrong = [c for c in valid_cases if not c['correct']]
    search_report = {}
    for key in ('nn_search','gt_search','zero_search'):
        rs = [c[key] for c in valid_cases]
        search_report[key] = dict(reached=sum(r['reached'] for r in rs),total=len(rs),
            first_branch_correct=sum(r['first_node'] in c['target'] for r,c in zip(rs,valid_cases)),
            expansions=distribution([r['expanded'] for r in rs]),
            route_regret=distribution([r['cost']-c['gt_optimal_value'] for r,c in zip(rs,valid_cases) if r['reached']]))
    selected = []
    for connector in ('F1_F2_ramp_4','F0_F1_straight_0'):
        failed = [g for g in eligible if g['connector']==connector and not g['correct']]
        for key in (lambda g:g['regret_sum'], lambda g:max(len(by_id[i]['nn_search']['node_chain']) for i in g['ids'])):
            pool = [g for g in failed if g['name'] not in selected]
            if pool:selected.append(max(pool,key=key)['name'])
    summary = dict(progress, selected_epoch=saved['epoch'],stage=stage,
        original_height_group=dict(correct=correct,total=len(eligible),accuracy=correct/len(eligible),regions=region),
        xy_audit=dict(groups=len(groups),native_same_xy=sum(x<.001 for x in final_xy),local_same_xy=sum(x<.001 for x in local_xy),local_xy_distance=distribution(local_xy)),
        label_audit=dict(audit,stored_remaining_max_error=max(label_errors),bellman_max_error=max(bellman_errors),
                         stored_root_q_max_error=max(q_errors),edge_weight_formula_max_error=max(weight_errors)),
        branch_analysis=dict(wrong_cases=len(wrong),positive_cases=len(valid_cases),wrong_regret=distribution([c['chosen_regret'] for c in wrong]),
            root_nonoptimal_margins=distribution(margins),relative_q_rmse=distribution([c['relative_q_rmse'] for c in valid_cases]),
            common_value_bias=distribution([c['common_value_bias'] for c in valid_cases]),
            all_pair_accuracy=sum(c['ranking_correct'] for c in cases)/max(1,sum(c['ranking_pairs'] for c in cases)),
            root_pair_accuracy=sum(c['root_ranking_correct'] for c in cases)/max(1,sum(c['root_ranking_pairs'] for c in cases))),
        feature_mask_group_accuracy=probe_groups,
        feature_probe_scope='Fixed checkpoint OOD feature masking and local finite differences. Not retrained ablations or legal new goals.',
        score_sensitivity_xyz_per_m=np.median([c['centered_score_derivative_per_m'] for c in valid_cases],axis=0),
        search=search_report,
        wrong_argmin_but_search_first_correct=sum(c['nn_search']['first_node'] in c['target'] for c in wrong),
        selected_groups=selected,elapsed_s=time.perf_counter()-started)
    save(out/'cases.json',cases)
    save(out/'groups.json',group_records)
    save(out/'summary.json',summary)
    metadata_diagnostics(out,manifest,cases,group_records,stage)
    print(json.dumps(clean(summary),ensure_ascii=False),flush=True)
    if args.audit_supervision:
        save(out/'supervision_audit.json',supervision_audit(root,manifest))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--audit-supervision',action='store_true')
    diagnose(parser.parse_args())


if __name__=='__main__':main()
