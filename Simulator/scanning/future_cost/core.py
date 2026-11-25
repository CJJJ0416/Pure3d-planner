"""Pure motion, provenance and world-voxel comparison helpers."""
from pathlib import Path
import hashlib
import json
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from common.io import atomic_json
from common.paths import ROOT


def digest_file(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest_arrays(*arrays):
    digest = hashlib.sha256()
    for value in arrays:
        value = np.ascontiguousarray(value)
        digest.update(str((value.shape, value.dtype.str)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def rotation_z(yaw):
    return Rotation.from_euler('z', yaw).as_matrix()


def read_mount(path):
    """Read the literal fixed joint used by the A1 MID360 xacro macro."""
    node = ET.parse(path).find(".//joint[@name='laser_livox_joint']")
    if node is None or node.attrib['type'] != 'fixed':
        raise ValueError('Expected fixed A1 laser_livox_joint')
    if node.find('parent').attrib['link'] != 'base':
        raise ValueError('Expected base -> laser_livox, not an IMU-origin mount')
    origin = node.find('origin')
    translation = np.fromstring(origin.attrib['xyz'], sep=' ')
    rpy = np.fromstring(origin.attrib['rpy'], sep=' ')
    if translation.shape != (3,) or rpy.shape != (3,):
        raise ValueError('Mount must contain three literal metric/radian values')
    return dict(source=str(Path(path).resolve()), sha256=digest_file(path),
                parent='base', child='laser_livox', translation=translation.tolist(),
                rpy=rpy.tolist(), rotation=Rotation.from_euler('xyz', rpy).as_matrix().tolist())


class BranchTrajectory:
    """Exact, fixed-attitude body motion, followed by the real sensor extrinsic."""
    def __init__(self, case, action, mount, history_s):
        self.start = np.asarray(case['body_xyz'], np.float64)
        self.rotation = rotation_z(case['yaw_rad'])
        self.velocity = np.asarray(action['velocity_body_mps'], np.float64)
        self.speed = float(np.linalg.norm(self.velocity))
        self.acceleration = float(action['acceleration_mps2'])
        if self.speed and self.acceleration <= 0:
            raise ValueError('Moving branches require positive acceleration')
        self.history_s = history_s
        self.mount_translation = np.asarray(mount['translation'])
        self.sensor_rotation = self.rotation @ np.asarray(mount['rotation'])

    def body(self, absolute_time):
        time = np.maximum(np.asarray(absolute_time, np.float64) - self.history_s, 0.)
        ramp = self.speed / self.acceleration if self.speed else 0.
        ramp_time = np.minimum(time, ramp)
        distance = .5 * self.acceleration * ramp_time ** 2 + self.speed * np.maximum(time-ramp, 0.)
        speed = np.minimum(self.acceleration * time, self.speed)
        direction = self.rotation @ self.velocity / self.speed if self.speed else np.zeros(3)
        return self.start + distance[..., None] * direction, speed[..., None] * direction

    def evaluate(self, absolute_time):
        position, _ = self.body(absolute_time)
        shape = np.asarray(absolute_time).shape
        return (position + self.rotation @ self.mount_translation,
                np.broadcast_to(self.sensor_rotation, shape + (3, 3)))


def make_cases(scene, body_height):
    cfg = scene['config']
    cases = []
    for sid, direction, name in [
            ('F0_F1_straight_0', 'down', 'down_f1_to_f0'),
            ('F1_F2_straight_0', 'down', 'down_f2_to_f1'),
            ('F0_F1_straight_0', 'up', 'up_f0_to_f1')]:
        record = next(row for row in scene['stairs'] if row['id'] == sid)
        angle = np.deg2rad(record['rotation_world_deg'])
        length = record['unrotated_footprint_m'][1]
        start = -(length - 2*cfg['connection_landing_m'])/2
        if direction == 'down':
            along = start + record['steps']*record['tread_depth_m'] + .8
            floor = record['to_floor']
            yaw = angle-np.pi/2
        else:
            along = start+record['tread_depth_m']-.8
            floor = record['from_floor']
            yaw = angle+np.pi/2
        xy = (rotation_z(angle) @ [0., along, 0.])[:2] + record['center_world_xyz'][:2]
        z = cfg['floor_z_m'][floor]
        cases.append(dict(id=name, feature_id=sid, kind=direction, floor=floor,
                          support_z_m=z, body_xyz=[*xy.tolist(), z+body_height],
                          yaw_rad=float((yaw+np.pi) % (2*np.pi)-np.pi)))
    feature = next(row for row in scene['capability_features'] if row['id'] == 'headroom_above_0')
    angle = np.deg2rad(cfg['yaw_deg'] + feature['rotation_deg'])
    along = -.75*cfg['tile_dim_m'][0]/2-1.
    xy = (rotation_z(angle) @ [0., along, 0.])[:2]+feature['center_world_xyz'][:2]
    z = cfg['floor_z_m'][feature['floor']]
    cases.append(dict(id='flat_obstacle_edge', feature_id=feature['id'], kind='flat',
                      floor=feature['floor'], support_z_m=z,
                      body_xyz=[*xy.tolist(), z+body_height],
                      yaw_rad=float((angle+np.pi/2+np.pi) % (2*np.pi)-np.pi)))
    return cases


def resolve_config(path, output=None, device='cuda:0'):
    from common.mapping.local_map import load_local_config
    cfg = json.loads(Path(path).read_text())
    for key in ('scene', 'output', 'local_config', 'mount_source', 'pattern'):
        cfg[key] = str((ROOT / cfg[key]).resolve())
    if output:
        cfg['output'] = str(Path(output).resolve())
    cfg['device'] = device
    cfg['local'] = load_local_config(cfg['local_config'], model=cfg['model'])
    cfg['local']['device'] = device
    if digest_file(cfg['local']['checkpoint']) != cfg['checkpoint_sha256']:
        raise ValueError('Frozen checkpoint checksum differs from the approved pilot')
    cfg['mount'] = read_mount(cfg['mount_source'])
    scene = json.loads((Path(cfg['scene'])/'scene.json').read_text())
    cfg['cases'] = make_cases(scene, cfg['body_height_m'])
    cfg['provenance'] = {str(p): digest_file(p) for p in [
        Path(path).resolve(), Path(cfg['local_config']), Path(cfg['scene'])/'scene.json',
        Path(cfg['scene'])/'terrain.obj', Path(cfg['pattern']), Path(cfg['mount_source'])]}
    cfg['contract'] = dict(frame='world', gravity_axis='+Z', units='metres',
        scan_profile='ideal static first returns, exact per-ray poses, no LIO',
        inference_scope='causal accumulated observed points only',
        training=False, motion_start='rest', pose_roll_pitch_rad=[0., 0.],
        range_profile='existing offline MID360 20m profile, not Gazebo 40m',
        missing_label='invalid/NaN, never zero', comparison='world XYZ voxel, not XY projection')
    if cfg['horizons_s'][0] != 0 or any(
            abs(t*cfg['scan_hz']-round(t*cfg['scan_hz'])) > 1e-8
            for t in [cfg['history_s'], *cfg['horizons_s']]):
        raise ValueError('History/horizons must align to complete scan boundaries')
    return cfg


def initialise_output(cfg):
    root = Path(cfg['output'])
    path = root/'config.resolved.json'
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise ValueError('Output already belongs to a different configuration. Use a new --output.')
    atomic_json(path, cfg)
    return root


def voxel_values(coord, cost, voxel):
    keys = np.floor(np.asarray(coord, np.float64)/voxel).astype(np.int64)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    counts = np.bincount(inverse)
    values = np.bincount(inverse, weights=cost)/counts
    return unique, values.astype(np.float32)


def inside(keys, lower, upper, voxel):
    center = (keys+.5)*voxel
    return ((center >= lower) & (center < upper)).all(1)


def compare_cost(current, future, voxel):
    """Join full 3D world keys. Missing values have masks and stay NaN."""
    ka, ca = voxel_values(current['coord'], current['trav_cost'], voxel)
    kb, cb = voxel_values(future['coord'], future['trav_cost'], voxel)
    union, inverse = np.unique(np.concatenate([ka, kb]), axis=0, return_inverse=True)
    va = np.full(len(union), np.nan, np.float32)
    vb = va.copy()
    va[inverse[:len(ka)]] = ca
    vb[inverse[len(ka):]] = cb
    valid_a, valid_b = np.isfinite(va), np.isfinite(vb)
    common = valid_a & valid_b
    delta = vb-va
    in_a = inside(union, current['lower'], current['upper'], voxel)
    in_b = inside(union, future['lower'], future['upper'], voxel)
    arrays = dict(world_voxel=union, current_cost=va, future_cost=vb,
                  valid_current=valid_a, valid_future=valid_b, delta=delta,
                  common=common, new_observed=~valid_a & valid_b & in_a,
                  new_roi=~valid_a & valid_b & ~in_a,
                  lost_inside_roi=valid_a & ~valid_b & in_b,
                  cropped=valid_a & ~valid_b & ~in_b)
    change = delta[common]
    stats = {key: int(arrays[key].sum()) for key in [
        'common', 'new_observed', 'new_roi', 'lost_inside_roi', 'cropped']}
    stats.update(current_voxels=len(ka), future_voxels=len(kb),
        mean_absolute_change=float(np.abs(change).mean()) if len(change) else None,
        absolute_change_p50=float(np.quantile(abs(change), .5)) if len(change) else None,
        absolute_change_p95=float(np.quantile(abs(change), .95)) if len(change) else None,
        maximum_absolute_change=float(abs(change).max()) if len(change) else None,
        mean_signed_change=float(change.mean()) if len(change) else None,
        increase_over_005_fraction=float((change > .05).mean()) if len(change) else None,
        decrease_over_005_fraction=float((change < -.05).mean()) if len(change) else None)
    return arrays, stats
