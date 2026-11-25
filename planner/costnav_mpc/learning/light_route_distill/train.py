"""Explicitly gated training. This module never trains as part of prepare/review."""
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

from . import DATA_TYPE, MODEL_TYPE
from .config import Config, save, sha
from .data import load_state, build_record
from .evaluate import evaluate, make_oracles, evaluate_rollouts, evaluate_z_ablations
from .model import LightRouteStudent, training_loss
from .runtime import RoutePlanner
from .review import render, select_examples, render_student_episodes
from .episodes import run_episode
from common.mapping.tomogram import Tomogram
from .progress import write_progress, bar


def atomic_checkpoint(path, value):
    temporary = path.with_suffix('.tmp'); torch.save(value, temporary); temporary.replace(path)


def allowed(row, stage):
    if stage == 0:
        return row['kind'] in ('flat', 'detour')
    if stage == 1:
        return row.get('connector_kind') != 'switchback' and not (
            row.get('connector_kind') == 'ramp' and row.get('connector_layout') == 'switchback')
    return True


def augment(raw, rng):
    result = dict(raw)
    theta = float(rng.uniform(-np.pi, np.pi)); c, s = np.cos(theta), np.sin(theta)
    rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]], np.float32)
    anchor = raw.get('map_anchor_xyz', raw['start_xyz'])
    result['node_xyz'] = ((raw['node_xyz']-anchor)@rotation.T+anchor).astype(np.float32)
    result['node_xyz'][:, 2] = raw['node_xyz'][:, 2]
    for name in ('start_xyz', 'body_xyz', 'next_xyz'):
        if name in raw:
            result[name] = ((raw[name]-anchor)@rotation.T+anchor).astype(np.float32)
            result[name][2] = raw[name][2]
    result['goal_xyz'] = ((raw['goal_xyz']-anchor)@rotation.T+anchor).astype(np.float32)
    result['goal_xyz'][2] = raw['goal_xyz'][2]
    if 'final_goal_xyz' in raw:
        result['final_goal_xyz'] = ((raw['final_goal_xyz']-anchor)@rotation.T+anchor).astype(np.float32)
        result['final_goal_xyz'][2] = raw['final_goal_xyz'][2]
    result['body_yaw'] = np.float32(raw.get('body_yaw', 0.)+theta)
    return result


@torch.no_grad()
def dagger(model, root, manifest, stage, oracles, directory, rng, limit=512, split='train'):
    """Recurse through VST local goals from student positions, never fixed endpoints."""
    directory.mkdir(parents=True, exist_ok=True); model.eval(); planner = RoutePlanner(model)
    source = Path(manifest['source_manifest']).parent
    role = 'independent_validation' if split == 'validation' else 'base'
    map_key = 'validation' if split == 'validation' else 'base'
    tomo = Tomogram.read(manifest['maps'][map_key]['path'])
    owner = np.load(Path(root)/'validation_owner.npy' if split == 'validation' else source/'owner.npy')
    episodes = [r for r in manifest['episodes'] if r['complete'] and r['split'] == split and allowed(r, stage)]
    generated = []; reports = []
    for index in rng.permutation(len(episodes))[:20]:
        row = episodes[int(index)]
        with np.load(row['schedule_file']) as f:
            schedule = {k: f[k] for k in f.files}
        episode = run_episode(schedule, tomo, owner, oracles[role], split, directory/f'episode_{row["id"]:04d}',
                              Config().seed+int(index), student=planner, max_steps=limit-len(generated))
        reports.append(dict(source_episode=row['id'], **episode))
        for item in episode['records']:
            generated.append(dict(item, split=split, kind=row['kind'], connector=row.get('connector'),
                                  pair_group=None, map_role=role, source='student_visited_state', source_episode=row['id'],
                                  connector_kind=row.get('connector_kind'), connector_layout=row.get('connector_layout')))
        if len(generated) >= limit:
            break
    save(directory/'manifest.json', dict(states=generated, episodes=reports, source_split=split, controller_changed=False,
                                         local_goal_rule='advance only after actual XYZ arrival, both waypoint gaps >=3m'))
    return generated, reports


def enrich_curriculum(manifest):
    """A switchback ramp belongs to the difficult stage even when named ramp."""
    lookup = {}
    for role, key in [('base', 'base'), ('independent_validation', 'validation')]:
        scene = Path(manifest['maps'][key]['path']).parent.parent/'scene/scene.json'
        data = json.loads(scene.read_text())
        lookup[role] = {r['id']: r for r in data['stairs']}
    for row in manifest['windows']+manifest.get('aux_windows', [])+manifest['episodes']:
        connector = lookup[row['map_role']].get(row.get('connector'), {})
        row['connector_kind'] = connector.get('kind')
        row['connector_layout'] = connector.get('ramp_layout')


def epoch_rows(initial, auxiliary, replay, rng):
    """Uniform episode sampling prevents long trajectories dominating batches."""
    def sample(rows, count):
        if not rows or count <= 0:
            return []
        grouped = {}
        for row in rows:
            group = (row['map_role'], row.get('episode_id', row.get('source_episode', -1)))
            grouped.setdefault(group, []).append(row)
        groups = list(grouped.values())
        return [group[int(rng.integers(len(group)))] for group in
                (groups[int(i)] for i in rng.integers(len(groups), size=count))]
    main_count = len(initial)
    replay_count = min(len(replay), round(main_count*.3/.7))
    rows = sample(initial, main_count)+sample(replay, replay_count)+sample(auxiliary, min(len(auxiliary), main_count//10))
    rng.shuffle(rows)
    return rows


def train(args):
    root = Path(args.dataset); manifest = json.loads((root/'manifest.json').read_text()); digest = sha(root/'manifest.json')
    audit = json.loads((root/'validation.json').read_text())
    expected_windows=getattr(args,'expected_windows',6000)
    dagger_per_round=getattr(args,'dagger_per_round',Config().dagger_per_round)
    if expected_windows not in (600,6000) or not 0<=dagger_per_round<=512:
        raise ValueError('Expected 600 or 6000 reviewed states, and 0 to 512 replay labels per round')
    if (manifest['type'] != DATA_TYPE or not manifest['complete'] or manifest['actual_windows'] != expected_windows
            or digest != args.reviewed_manifest_sha256 or audit['manifest_sha256'] != digest or not audit['passed']):
        raise ValueError(f'Training requires the completed, validated and explicitly reviewed {expected_windows}-state manifest')
    if expected_windows==600 and (manifest.get('stage')!='curated_600' or manifest.get('curation',{}).get('near_duplicate_pairs_after')!=0
            or not audit.get('cleaning_checked') or audit.get('near_duplicate_pairs')!=0):
        raise ValueError('The 600-state run requires the audited, cleaned dataset contract')
    if not audit['teacher_detour_coverage_ready']:
        raise ValueError('Dataset has insufficient initially-away detour examples. Review teacher coverage first.')
    enrich_curriculum(manifest)
    if not 6 <= args.epochs <= 30:
        raise ValueError('Use 6 to 30 curriculum epochs')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    output = Path(args.output); output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1); torch.manual_seed(Config().seed); np.random.seed(Config().seed); random.seed(Config().seed)
    rng = np.random.default_rng(Config().seed)
    model = LightRouteStudent().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    oracles = make_oracles(root, manifest)
    training = [r for r in manifest['windows'] if r['split'] == 'train']
    auxiliary = [r for r in manifest.get('aux_windows', []) if r['split'] == 'train']
    validation = [r for r in manifest['windows'] if r['split'] == 'validation']
    fixed_rows = select_examples(validation); replay = []; history = []; best = {}; stage = 0; stage_start = 1
    status = dict(type=MODEL_TYPE, data_type=DATA_TYPE, dataset_sha256=digest, tracking='existing MPC frozen',
                  optimizer=dict(name='AdamW', learning_rate=1e-3, weight_decay=1e-4, gradient_clip=5., effective_batch=8),
                  sources={p.name: sha(p) for p in Path(__file__).parent.glob('*.py')},
                  complete=False, training_started=True, curriculum_complete=False, history=history,
                  data_windows=expected_windows,device=args.device,dagger_per_round=dagger_per_round,optimizer_steps=0)
    save(output/'training.json', status)
    write_progress(output/'progress.json', dict(training_started=True, complete=False), 'training', 0, args.epochs,
                   '训练轮次', bars=dict(training=bar(0, args.epochs, '训练轮次')))
    for epoch in range(1, args.epochs+1):
        began = perf_counter(); model.train(); optimizer.zero_grad(set_to_none=True); total = 0.
        rows = epoch_rows([r for r in training if allowed(r, stage)], [r for r in auxiliary if allowed(r, stage)],
                          [r for r in replay if allowed(r, stage)], rng)
        for at, row in enumerate(rows):
            raw = augment(load_state(root, row), rng)
            loss, _, _ = training_loss(model, raw, args.device)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('Non-finite training loss')
            denominator = min(8, len(rows)-(at//8)*8)
            (loss/denominator).backward(); total += float(loss.detach())
            if (at+1) % 8 == 0 or at+1 == len(rows):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step(); optimizer.zero_grad(set_to_none=True)
                status['optimizer_steps']+=1
                if status['optimizer_steps']==1:save(output/'training.json',status)
            if (at+1) % 50 == 0 or status['optimizer_steps']==1:
                write_progress(output/'progress.json', dict(epoch=epoch, stage=stage, loss=total/(at+1),
                    optimizer_steps=status['optimizer_steps'],data_windows=expected_windows), 'training',
                    at+1, len(rows), f'第{epoch}轮样本', bars=dict(training=bar(epoch-1, args.epochs, '已完成轮次'),
                    epoch=bar(at+1, len(rows), f'第{epoch}轮样本')))
        item = dict(epoch=epoch, stage=stage, loss=total/len(rows), elapsed_s=perf_counter()-began)
        qualified = False
        if epoch % 3 == 0:
            def validation_progress(done, count):
                write_progress(output/'progress.json', dict(epoch=epoch, stage=stage), 'validation', done, count,
                    '验证样本', bars=dict(training=bar(epoch-1, args.epochs, '已完成轮次'), validation=bar(done, count, '验证样本')))
            result = evaluate(model, root, [r for r in validation if allowed(r, stage)], oracles, progress=validation_progress)
            item['validation'] = {k: v for k, v in result.items() if k != 'samples'}
            render(root, output/f'review_epoch_{epoch:02d}', fixed_rows, RoutePlanner(model))
            # Full route traces within each fixed observed snapshot are saved.
            # They are never described as Gazebo or velocity-tracking evidence.
            eligible = [r for r in validation if allowed(r, stage)]
            diagnostic_rows = [eligible[int(i)] for i in np.linspace(0, len(eligible)-1, min(64, len(eligible)), dtype=int)]
            full = evaluate_rollouts(model, root, diagnostic_rows)
            save(output/f'review_epoch_{epoch:02d}'/'rollouts.json', full)
            result['local_goal_success_rate'] = full['local_goal_success_rate']
            result['rollout_windows'] = full['windows']
            result['rollout_illegal_edges'] = full['illegal_edges']
            save(output/f'validation_{epoch:02d}.json', result)
            item['validation']['local_goal_success_rate'] = result['local_goal_success_rate']
            qualified = (epoch-stage_start+1 >= 6 and result['teacher_pool_ranking_accuracy'] >= .85
                and result['student_oracle_candidate_coverage'] >= .75 and result['local_goal_success_rate'] >= .85
                and result['illegal_edges'] == 0 and full['illegal_edges'] == 0)
            item['stage_passed'] = qualified
            payload = dict(type=MODEL_TYPE, model=model.state_dict(), config=Config().record(), dataset_sha256=digest,
                           epoch=epoch, stage=stage, validation=item['validation'])
            if result['loss'] < best.get(stage, float('inf')):
                best[stage] = result['loss']; atomic_checkpoint(output/f'best_stage_{stage}.pt', payload)
            if qualified:
                atomic_checkpoint(output/f'qualified_stage_{stage}.pt', payload)
            atomic_checkpoint(output/f'epoch_{epoch:02d}.pt', payload)
            if epoch >= 6 and dagger_per_round>0:
                added, _ = dagger(model, root, manifest, stage, oracles, output/f'dagger_epoch_{epoch:02d}',
                                  rng, limit=dagger_per_round)
                replay.extend(added)
                if len(replay) > Config().dagger_capacity:
                    ids = rng.choice(len(replay), Config().dagger_capacity, replace=False)
                    replay = [replay[int(i)] for i in ids]
            _, episode_reviews = dagger(model, root, manifest, stage, oracles, output/f'review_epoch_{epoch:02d}'/'recursive',
                                         np.random.default_rng(Config().seed), limit=512, split='validation')
            save(output/f'review_epoch_{epoch:02d}'/'recursive_episodes.json', episode_reviews)
            render_student_episodes(manifest, episode_reviews, output/f'review_epoch_{epoch:02d}'/'recursive_plots')
        history.append(item)
        atomic_checkpoint(output/'latest.pt', dict(type=MODEL_TYPE, model=model.state_dict(), optimizer=optimizer.state_dict(),
                          config=Config().record(), epoch=epoch, stage=stage, dataset_sha256=digest))
        if qualified and stage < 2:
            stage += 1; stage_start = epoch+1
        elif qualified:
            status['curriculum_complete'] = True
        status.update(epochs_completed=epoch, next_stage=stage, dagger_states=len(replay)); save(output/'training.json', status)
        write_progress(output/'progress.json', dict(epoch=epoch, stage=stage, loss=item['loss']), 'epoch_complete',
            epoch, args.epochs, '训练轮次', bars=dict(training=bar(epoch, args.epochs, '训练轮次')))
        print(json.dumps(item), flush=True)
    selected = output/f'best_stage_{history[-1]["stage"]}.pt'
    if status['curriculum_complete']:
        selected = output/'qualified_stage_2.pt'
    saved = torch.load(selected, map_location=args.device, weights_only=True); model.load_state_dict(saved['model'])
    def test_progress(done, count):
        write_progress(output/'progress.json', dict(training_complete=True, test_complete=False), 'test', done, count,
            '测试样本', bars=dict(training=bar(args.epochs, args.epochs, '训练轮次'), test=bar(done, count, '测试样本')))
    test_rows = [r for r in manifest['windows'] if r['split'] == 'test']
    result = evaluate(model, root, test_rows, oracles, progress=test_progress)
    result.update(checkpoint_sha256=sha(selected), checkpoint_stage=saved['stage'])
    def rollout_progress(done, count):
        write_progress(output/'progress.json', dict(training_complete=True, test_complete=False), 'test_rollouts',
            done, count, '测试集逐步选路', bars=dict(training=bar(args.epochs, args.epochs, '训练轮次'),
            test=bar(done, count, '测试集逐步选路')))
    route_test = evaluate_rollouts(model, root, test_rows, progress=rollout_progress)
    save(output/'test_rollouts.json', route_test)
    result.update(local_goal_success_rate=route_test['local_goal_success_rate'],
                  hard_detour_goal_success_rate=route_test['hard_detour_goal_success_rate'],
                  rollout_illegal_edges=route_test['illegal_edges'])
    save(output/'test.json', result)
    height_rows = [r for r in test_rows if abs(r.get('goal_delta_z', 0.)) > .15]
    ablation_rows = height_rows[::max(1, len(height_rows)//64)][:64]
    save(output/'z_ablations.json', evaluate_z_ablations(model, root, ablation_rows))
    render(root, output/'test_review', student=RoutePlanner(model))
    _, test_episodes = dagger(model, root, manifest, 2, oracles, output/'test_recursive',
                              np.random.default_rng(Config().seed), limit=4096, split='test')
    save(output/'test_recursive_episodes.json', dict(episodes=test_episodes,
        scope='long-route graph rollout including outside-window local goals, separate from primary local-goal metrics'))
    render_student_episodes(manifest, test_episodes, output/'test_recursive_plots')
    status.update(complete=True, selected_checkpoint=str(selected.resolve()), selected_stage=saved['stage'],
                  offline_route_metrics_passed=bool(saved['stage'] == 2 and status['curriculum_complete']
                    and result['local_goal_success_rate'] >= .9
                    and result['hard_detour_goal_success_rate'] is not None
                    and result['hard_detour_goal_success_rate'] >= .85
                    and result['illegal_edges'] == 0 and result['rollout_illegal_edges'] == 0),
                  test_complete=True, tracking_or_gazebo_verified=False)
    save(output/'training.json', status)
    write_progress(output/'progress.json', dict(complete=True, curriculum_complete=status['curriculum_complete'],
        offline_route_metrics_passed=status['offline_route_metrics_passed']), 'complete', args.epochs, args.epochs,
        '训练轮次', 'complete' if status['offline_route_metrics_passed'] else 'complete_not_qualified')
