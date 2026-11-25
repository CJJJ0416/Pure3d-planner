"""Causal branch capture and the unchanged frozen local cost inference route."""
from pathlib import Path
import gc
import json
import time

import numpy as np

from common.io import atomic_json
from common.mapping.box import LioBox
from common.mapping.local_map import ContextVoxelMap
from utils.Filter.knn import LocalKNNFilter
from .core import (BranchTrajectory, compare_cost, digest_arrays, digest_file,
                   load_npz, save_npz, rotation_z)


def progress(event, **values):
    print(json.dumps(dict(event=event, **values), ensure_ascii=False), flush=True)


def hname(seconds):
    return f'h{round(seconds*1000):04d}'


def snapshot_dir(root, case_id, action, horizon):
    return Path(root)/case_id/('common' if horizon == 0 else action)/hname(horizon)


def validate_poses(mesh, cfg, cases):
    """Mesh is used only to check prescribed flat-platform poses, never as cost input."""
    import open3d as o3d
    scene = o3d.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)),
                        o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))
    records = []
    for case in cases:
        probes = []
        for action in cfg['actions'].values():
            traj = BranchTrajectory(case, action, cfg['mount'], cfg['history_s'])
            for t in np.linspace(0, cfg['horizons_s'][-1], 16):
                body, _ = traj.body(cfg['history_s']+t)
                for dx in (-.4, 0., .4):
                    for dy in (-.3, 0., .3):
                        xyz = body+rotation_z(case['yaw_rad']) @ [dx, dy, 0.]
                        probes.append([xyz[0], xyz[1], case['support_z_m']+.025])
        probes = np.asarray(probes)
        rays = np.c_[probes, np.tile([0., 0., -1.], (len(probes), 1))].astype(np.float32)
        distance = scene.cast_rays(o3d.core.Tensor(rays))['t_hit'].numpy()
        error = np.abs(probes[:, 2]-distance-case['support_z_m'])
        ok = np.isfinite(error).all() and error.max() < .003
        record = dict(case=case['id'], flat_platform_valid=bool(ok), probes=len(probes),
                      missing=int((~np.isfinite(distance)).sum()),
                      maximum_height_error_m=float(error.max()) if np.isfinite(error).all() else None)
        records.append(record)
        if not ok:
            raise ValueError(f'Branch leaves the prescribed platform: {record}')
    return records


def new_map(cfg):
    c = cfg['local']
    return (ContextVoxelMap(c['voxel_m'], c['max_voxels'], c['core_size_m'],
                            c['context_m'], c['context_mode']),
            LioBox(c['box_size_m'], c['voxel_m'], c['box_shift_m']),
            LocalKNNFilter(c['knn_filter']))


def ingest(mapping, box, trajectory, scan, frame, cfg):
    # End-of-scan pose updates bounds. Returns are deskewed with their own exact poses.
    end = (frame+1)/cfg['scan_hz']
    pose, _ = trajectory.body(end)
    if box.update(pose):
        mapping.set_bounds(box.lower, box.upper)
    mapping.add(scan['truth_coord'], end-cfg['history_s'])


def store_scan(path, data, frame, trajectory, cfg):
    n = cfg['rays_per_scan']
    times = frame/cfg['scan_hz']+(np.arange(n)+.5)/(n*cfg['scan_hz'])
    position, velocity = trajectory.body(times)
    sensor, _ = trajectory.evaluate(times)
    save_npz(path, **data, frame=np.int64(frame),
             stamp_s=np.float64((frame+1)/cfg['scan_hz']-cfg['history_s']),
             ray_time_s=times-cfg['history_s'], body_position_world=position.astype(np.float32),
             body_velocity_world=velocity.astype(np.float32), sensor_position_world=sensor.astype(np.float32),
             body_rotation_world=trajectory.rotation, sensor_rotation_world=trajectory.sensor_rotation)


def store_snapshot(folder, mapping, box, filtering, trajectory, cfg, frame):
    started = time.perf_counter()
    raw = mapping.snapshot()
    snapshot_s = time.perf_counter()-started
    filtered = filtering.apply(raw)
    pose, velocity = trajectory.body((frame+1)/cfg['scan_hz'])
    arrays = dict(coord=filtered.coord, context_coord=filtered.context_coord,
        query_indices=filtered.query_indices, raw_coord=raw.coord, raw_context_coord=raw.context_coord,
        query_keep=getattr(filtered, 'query_keep', np.ones(len(raw.coord), bool)),
        lower=box.lower, upper=box.upper, body_xyz=pose, body_velocity_world=velocity,
        body_rotation_world=trajectory.rotation, revision=np.int64(filtered.revision),
        query_revision=np.int64(filtered.query_revision),
        context_revision=np.int64(filtered.context_revision),
        stamp_s=np.float64((frame+1)/cfg['scan_hz']-cfg['history_s']), last_scan_frame=np.int64(frame))
    save_npz(folder/'snapshot.npz', **arrays)
    report = dict(filtered.metadata, snapshot_wall_s=snapshot_s,
                  context_hash=digest_arrays(filtered.context_coord),
                  query_hash=digest_arrays(filtered.coord, filtered.query_indices),
                  last_scan_frame=frame, stamp_s=float(arrays['stamp_s']),
                  raw_map_hash=digest_arrays(raw.context_coord, raw.coord, raw.query_indices),
                  body_xyz=pose.tolist())
    atomic_json(folder/'snapshot.json', report)
    return report


def scan_cases(cfg, cases):
    import trimesh
    from Simulator.scanning.raycast import RollingRayCaster
    root = Path(cfg['output'])
    mesh = trimesh.load(Path(cfg['scene'])/'terrain.obj', force='mesh', process=False)
    validation = validate_poses(mesh, cfg, cases)
    atomic_json(root/'pose_validation.json', validation)
    caster_cfg = dict(cfg, warp_cache=str(root/'.warp_cache'))
    # The existing kernel takes two actor handles even with dynamic=False.
    dummy = trimesh.creation.box(extents=[.01, .01, .01])
    caster = RollingRayCaster(mesh, [dummy, dummy], caster_cfg)
    history_frames = round(cfg['history_s']*cfg['scan_hz'])
    future_frames = round(cfg['horizons_s'][-1]*cfg['scan_hz'])
    boundaries = {history_frames+round(t*cfg['scan_hz'])-1: t for t in cfg['horizons_s'][1:]}
    for case in cases:
        complete = root/case['id']/'capture.json'
        if complete.exists() and 'capture_timing_s' in json.loads(complete.read_text()):
            progress('capture_cached', case=case['id'])
            continue
        started = time.perf_counter()
        capture_timing = dict(raycast_s=0., scan_write_s=0., map_maintenance_s=0., snapshot_knn_write_s=0.)
        trajectories = {name: BranchTrajectory(case, action, cfg['mount'], cfg['history_s'])
                        for name, action in cfg['actions'].items()}
        maps = {name: new_map(cfg) for name in trajectories}
        rng = {name: np.random.default_rng(cfg['seed']) for name in trajectories}
        try:
            common_trajectory = trajectories['stop']
            for frame in range(history_frames):
                tick = time.perf_counter()
                scan = caster.scan(frame, common_trajectory, False, False, rng['stop'])
                capture_timing['raycast_s'] += time.perf_counter()-tick
                tick = time.perf_counter()
                store_scan(root/case['id']/'common'/'scans'/f'{frame:04d}.npz', scan, frame, common_trajectory, cfg)
                capture_timing['scan_write_s'] += time.perf_counter()-tick
                # Replay exactly the same arrays into separate native maps. Never copy a C handle.
                for name, (mapping, box, _) in maps.items():
                    tick = time.perf_counter()
                    ingest(mapping, box, trajectories[name], scan, frame, cfg)
                    capture_timing['map_maintenance_s'] += time.perf_counter()-tick
            fork_hashes = {}
            for name, (mapping, box, _) in maps.items():
                snap = mapping.snapshot()
                fork_hashes[name] = digest_arrays(snap.context_coord, snap.coord, snap.query_indices,
                                                 box.lower, box.upper)
            if len(set(fork_hashes.values())) != 1:
                raise AssertionError('The action branches do not share identical past observations')
            mapping, box, filtering = maps['stop']
            tick = time.perf_counter()
            initial = store_snapshot(snapshot_dir(root, case['id'], 'stop', 0), mapping, box,
                                     filtering, common_trajectory, cfg, history_frames-1)
            capture_timing['snapshot_knn_write_s'] += time.perf_counter()-tick
            # Warm only KNN caches at the fork. It has no cumulative map effect.
            for name, (mapping, _, filtering) in maps.items():
                if name != 'stop':
                    snap = filtering.apply(mapping.snapshot())
                    if digest_arrays(snap.coord, snap.query_indices) != initial['query_hash']:
                        raise AssertionError('KNN query differs at the common fork')
            for frame in range(history_frames, history_frames+future_frames):
                names = list(trajectories)
                tick = time.perf_counter()
                scans = caster.scan_batch(frame, [trajectories[k] for k in names], False, False,
                                          [rng[k] for k in names])
                capture_timing['raycast_s'] += time.perf_counter()-tick
                for name, scan in zip(names, scans):
                    mapping, box, filtering = maps[name]
                    tick = time.perf_counter()
                    store_scan(root/case['id']/name/'scans'/f'{frame:04d}.npz', scan, frame, trajectories[name], cfg)
                    capture_timing['scan_write_s'] += time.perf_counter()-tick
                    tick = time.perf_counter()
                    ingest(mapping, box, trajectories[name], scan, frame, cfg)
                    capture_timing['map_maintenance_s'] += time.perf_counter()-tick
                    if frame in boundaries:
                        tick = time.perf_counter()
                        store_snapshot(snapshot_dir(root, case['id'], name, boundaries[frame]),
                                       mapping, box, filtering, trajectories[name], cfg, frame)
                        capture_timing['snapshot_knn_write_s'] += time.perf_counter()-tick
            atomic_json(complete, dict(case=case, fork_hashes=fork_hashes,
                common_history_frames=history_frames, future_frames_per_action=future_frames,
                ray_pattern_sha256=caster.pattern_sha256, capture_wall_s=time.perf_counter()-started,
                capture_timing_s=capture_timing,
                status='complete', no_future_observations_in_current=True))
            progress('capture_complete', case=case['id'], elapsed_s=time.perf_counter()-started)
        finally:
            for mapping, _, _ in maps.values():
                mapping.close()
    del caster, mesh
    gc.collect()


def prediction_task(predictor, folder, model_hash):
    snap = load_npz(folder/'snapshot.npz')
    snapshot_report = json.loads((folder/'snapshot.json').read_text())
    began = time.perf_counter()
    costs, report = predictor.predict(snap['context_coord'], query_indices=snap['query_indices'])
    elapsed = time.perf_counter()-began
    if costs.shape != (len(snap['coord']),) or not np.isfinite(costs).all() or np.any((costs < 0) | (costs > 1)):
        raise ValueError('Invalid pointwise cost output')
    save_npz(folder/'prediction.npz', coord=snap['coord'], trav_cost=costs,
             valid=np.ones(len(costs), bool), lower=snap['lower'], upper=snap['upper'],
             stamp_s=snap['stamp_s'], revision=snap['revision'],
             body_xyz=snap['body_xyz'], body_rotation_world=snap['body_rotation_world'])
    preprocessing = snapshot_report.get('knn_filter', {})
    report.update(stamp_s=float(snap['stamp_s']), revision=int(snap['revision']),
        checkpoint_sha256=model_hash, context_hash=snapshot_report['context_hash'],
        query_hash=snapshot_report['query_hash'], knn_filter=preprocessing,
        pipeline_s=elapsed+snapshot_report['snapshot_wall_s']+preprocessing.get('filter_s', 0.),
        inference_wall_s=elapsed, snapshot_wall_s=snapshot_report['snapshot_wall_s'],
        logical_time=True, timing_scope='snapshot + KNN + inference, no ROS or LIO')
    atomic_json(folder/'prediction.json', report)
    return costs, report


def predict_cases(cfg, cases):
    from common.cost.predict import BlockCostPredictor
    root, local = Path(cfg['output']), cfg['local']
    pending = [case for case in cases if not (root/case['id']/'analysis.json').exists()]
    if not pending:
        return
    started = time.perf_counter()
    predictor = BlockCostPredictor(local['checkpoint'], local['condition'], local['core_size_m'],
        local['context_m'], cfg['device'], local['expected_epoch'], local['expected_encoder'])
    if predictor.metadata['sha256'] != cfg['checkpoint_sha256']:
        raise ValueError('Loaded a different model')
    parameters = [*predictor.encoder.parameters(), *predictor.head.parameters()]
    if predictor.encoder.training or predictor.head.training or any(p.requires_grad for p in parameters):
        raise AssertionError('Pilot requires frozen eval-mode encoder and cost head')
    atomic_json(root/'model.json', dict(predictor.metadata,
        runtime_frozen=True, trainable_parameters=0, initialisation_s=time.perf_counter()-started))
    for case in pending:
        if not (root/case['id']/'capture.json').exists():
            raise ValueError(f'Missing completed scan capture: {case["id"]}')
        predictor.cache = {}
        initial_dir = snapshot_dir(root, case['id'], 'stop', 0)
        costs, _ = prediction_task(predictor, initial_dir, cfg['checkpoint_sha256'])
        initial = load_npz(initial_dir/'prediction.npz')
        snapshot = load_npz(initial_dir/'snapshot.npz')
        # Force actual re-encoding, rather than comparing the same cached vector twice.
        repeat, repeat_report = predictor.predict(snapshot['context_coord'], force_full=True,
                                                  query_indices=snapshot['query_indices'])
        maximum = float(abs(repeat-costs).max())
        atomic_json(root/case['id']/'determinism.json', dict(maximum_cost_difference=maximum,
            threshold=1e-3, passed=maximum <= 1e-3, force_reencode=True, repeat=repeat_report))
        if maximum > 1e-3:
            raise ValueError(f'Fixed-input nondeterminism exceeds 1e-3: {maximum}')
        common_cache = predictor.cache.copy()
        rows = []
        for name in cfg['actions']:
            predictor.cache = common_cache.copy()
            for horizon in cfg['horizons_s'][1:]:
                folder = snapshot_dir(root, case['id'], name, horizon)
                _, report = prediction_task(predictor, folder, cfg['checkpoint_sha256'])
                future = load_npz(folder/'prediction.npz')
                arrays, stats = compare_cost(initial, future, local['voxel_m'])
                save_npz(folder/'comparison.npz', **arrays)
                row = dict(action=name, horizon_s=horizon, **stats, points=report['points'],
                    timing=report['timing'], pipeline_s=report['pipeline_s'],
                    encoder_calls=report['encoder_calls'], cache_hits=report['cache_hits'])
                atomic_json(folder/'comparison.json', row)
                rows.append(row)
                progress('prediction_complete', case=case['id'], action=name, horizon_s=horizon,
                         mean_absolute_change=stats['mean_absolute_change'], points=report['points'])
        atomic_json(root/case['id']/'analysis.json', dict(case=case, rows=rows, status='complete'))
        from .visualize import render_case
        render_case(cfg, case)
        progress('case_preview_ready', case=case['id'], image=str(root/case['id']/'cost_grid.png'))
    if digest_file(local['checkpoint']) != cfg['checkpoint_sha256']:
        raise AssertionError('Frozen checkpoint changed during pilot')


def replay_verify(cfg, case):
    """Independently reconstruct raw snapshots using only eligible saved scans."""
    root = Path(cfg['output'])
    history = [load_npz(path) for path in sorted((root/case['id']/'common'/'scans').glob('*.npz'))]
    assert len(history) == round(cfg['history_s']*cfg['scan_hz'])
    hashes = {}
    checked = 0
    for name, action in cfg['actions'].items():
        trajectory = BranchTrajectory(case, action, cfg['mount'], cfg['history_s'])
        mapping, box, _ = new_map(cfg)
        try:
            for scan in history:
                assert float(scan['stamp_s']) <= 0
                ingest(mapping, box, trajectory, scan, int(scan['frame']), cfg)
            snap = mapping.snapshot()
            hashes[name] = digest_arrays(snap.context_coord, snap.coord, snap.query_indices, box.lower, box.upper)
            for horizon in cfg['horizons_s']:
                if horizon:
                    previous = cfg['horizons_s'][cfg['horizons_s'].index(horizon)-1]
                    for frame in range(round((cfg['history_s']+previous)*cfg['scan_hz']),
                                       round((cfg['history_s']+horizon)*cfg['scan_hz'])):
                        scan = load_npz(root/case['id']/name/'scans'/f'{frame:04d}.npz')
                        assert float(scan['stamp_s']) <= horizon+1e-9
                        ingest(mapping, box, trajectory, scan, frame, cfg)
                snap = mapping.snapshot()
                folder = snapshot_dir(root, case['id'], name, horizon)
                stored = load_npz(folder/'snapshot.npz')
                np.testing.assert_array_equal(snap.context_coord, stored['raw_context_coord'])
                np.testing.assert_array_equal(snap.coord, stored['raw_coord'])
                checked += 1
        finally:
            mapping.close()
    assert len(set(hashes.values())) == 1
    capture = json.loads((root/case['id']/'capture.json').read_text())
    assert hashes == capture['fork_hashes']
    return dict(causal_snapshots_reconstructed=checked, identical_fork_hashes=hashes)


def verify_cases(cfg, cases):
    root = Path(cfg['output'])
    results, all_rows, phase_rows = [], [], []
    groups, samples = [], []
    for case in cases:
        directory = root/case['id']
        relative = lambda path: str(Path(path).relative_to(root))
        groups.append(dict(id=case['id'], case=case,
            common_history_scans=[relative(p) for p in sorted((directory/'common'/'scans').glob('*.npz'))],
            current_snapshot=relative(snapshot_dir(root, case['id'], 'stop', 0)/'snapshot.npz'),
            current_cost=relative(snapshot_dir(root, case['id'], 'stop', 0)/'prediction.npz')))
        capture = json.loads((directory/'capture.json').read_text())
        determinism = json.loads((directory/'determinism.json').read_text())
        replay = replay_verify(cfg, case)
        assert len(set(capture['fork_hashes'].values())) == 1
        assert determinism['passed']
        initial = load_npz(snapshot_dir(root, case['id'], 'stop', 0)/'snapshot.npz')
        assert float(initial['stamp_s']) == 0
        horizon_rows = []
        for name, action in cfg['actions'].items():
            samples.append(dict(id=f'{case["id"]}/{name}', same_history_group=case['id'],
                action_body=action,
                future_scans=[relative(p) for p in sorted((directory/name/'scans').glob('*.npz'))],
                targets=[dict(horizon_s=h, snapshot=relative(snapshot_dir(root, case['id'], name, h)/'snapshot.npz'),
                    cost=relative(snapshot_dir(root, case['id'], name, h)/'prediction.npz'),
                    comparison=relative(snapshot_dir(root, case['id'], name, h)/'comparison.npz'))
                    for h in cfg['horizons_s'][1:]]))
            trajectory = BranchTrajectory(case, action, cfg['mount'], cfg['history_s'])
            for horizon in cfg['horizons_s']:
                folder = snapshot_dir(root, case['id'], name, horizon)
                snap = load_npz(folder/'snapshot.npz')
                output = load_npz(folder/'prediction.npz')
                assert abs(float(snap['stamp_s'])-horizon) < 1e-8
                assert int(snap['last_scan_frame']) == round((cfg['history_s']+horizon)*cfg['scan_hz'])-1
                np.testing.assert_array_equal(snap['coord'], output['coord'])
                np.testing.assert_array_equal(snap['context_coord'][snap['query_indices']], snap['coord'])
                np.testing.assert_allclose(snap['body_xyz'], trajectory.body(cfg['history_s']+horizon)[0])
                assert np.isfinite(output['trav_cost']).all() and output['valid'].all()
                assert len(output['trav_cost']) == len(output['coord'])
                report = json.loads((folder/'prediction.json').read_text())
                assert report['checkpoint_sha256'] == cfg['checkpoint_sha256']
                assert report['context_hash'] == digest_arrays(snap['context_coord'])
                assert report['query_hash'] == digest_arrays(snap['coord'], snap['query_indices'])
                if name == 'stop' or horizon:
                    phase_rows.append(dict(pipeline_s=report['pipeline_s'], **report['timing'],
                        knn_s=report['knn_filter'].get('filter_s', 0.)))
                if horizon:
                    comparison = load_npz(folder/'comparison.npz')
                    assert np.isnan(comparison['current_cost'][~comparison['valid_current']]).all()
                    assert np.isnan(comparison['future_cost'][~comparison['valid_future']]).all()
                    row = json.loads((folder/'comparison.json').read_text())
                    all_rows.append(dict(case=case['id'], **row))
                horizon_rows.append(dict(action=name, horizon_s=horizon, points=len(output['coord'])))
            files = sorted((directory/name/'scans').glob('*.npz'))
            assert len(files) == round(cfg['horizons_s'][-1]*cfg['scan_hz'])
            previous = 0.
            for path in files:
                scan = load_npz(path)
                assert scan['ray_time_s'].min() > previous-1e-9
                assert scan['ray_time_s'].max() < float(scan['stamp_s'])
                previous = float(scan['stamp_s'])
                ids = scan['ray_id']
                reconstructed = (scan['coord'] @ scan['sensor_rotation_world'].T
                                 + scan['sensor_position_world'][ids])
                np.testing.assert_allclose(reconstructed, scan['truth_coord'], atol=5e-6, rtol=1e-6)
        results.append(dict(case=case['id'], passed=True, determinism=determinism['maximum_cost_difference'], replay=replay,
                            snapshots=horizon_rows))
    timing = {key: dict(p50=float(np.median([row[key] for row in phase_rows])),
                       p95=float(np.quantile([row[key] for row in phase_rows], .95)))
              for key in phase_rows[0]}
    summary = dict(status='complete', training=False, physical_validation=False,
        cases=len(cases), branches=len(cases)*len(cfg['actions']),
        unique_predictions=len(cases)*(1+len(cfg['actions'])*(len(cfg['horizons_s'])-1)),
        visual_panels=len(cases)*len(cfg['actions'])*len(cfg['horizons_s']),
        horizons_s=cfg['horizons_s'], model_sha256=cfg['checkpoint_sha256'],
        checks=results, comparisons=all_rows, timing_s=timing,
        capture_timing_s={case['id']: json.loads((root/case['id']/'capture.json').read_text()).get('capture_timing_s')
                          for case in cases},
        timing_scope='offline snapshot + KNN + frozen inference. No ROS, no LIO. Includes cold first prediction.')
    atomic_json(root/'summary.json', summary)
    atomic_json(root/'dataset_index.json', dict(version=1, frame='world', units='metres',
        purpose='action-conditioned future cost supervision preview', training=False,
        checkpoint_sha256=cfg['checkpoint_sha256'], history_s=cfg['history_s'],
        split=None, groups=groups, samples=samples,
        split_note='Pilot only. Keep all samples sharing a history group together in future splits.'))
    progress('verification_complete', cases=len(cases), branches=summary['branches'])
    return summary
