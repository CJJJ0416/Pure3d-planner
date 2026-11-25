"""Build a scene-matched, cached native VST map for the global path publisher.

Usage: python -m common.planning.prepare_vst_reference --scene <mesh scene folder>
No learned cost, local LIO map, or navigation controller is changed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys
import time

from common.io import atomic_json
from common.paths import ROOT


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene', type=Path, required=True)
    p.add_argument('--spacing', type=float, default=.05)
    args = p.parse_args()
    source = args.scene.resolve()/'terrain.obj'
    folder = args.scene.resolve().parent/'global_reference'
    folder.mkdir(parents=True, exist_ok=True)
    teacher_config = ROOT/'third_party_lib/vst_global_planner/configs/teacher_building.json'
    identity = dict(mesh_sha256=sha(source), teacher_sha256=sha(teacher_config), spacing_m=args.spacing)
    result = folder/'vst_nominal.pickle'
    manifest = folder/'manifest.json'
    if result.exists() and manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved['identity'] == identity and saved['tomogram_sha256'] == sha(result):
            print(json.dumps(dict(cached=True, output=str(result))), flush=True)
            return
    import trimesh
    from utils.mesh_sampling import sample_surface
    sys.path.insert(0, str(ROOT/'third_party_lib/vst_global_planner/src'))
    from vst_global_planner.conditioned_teacher import ConditionedTeacher
    began = time.perf_counter()
    mesh = trimesh.load(source, force='mesh', process=False)
    points, sampling = sample_surface(mesh, args.spacing)
    sampled = time.perf_counter()
    print(json.dumps(dict(event='mesh_sampled', points=len(points), sampling_s=sampled-began)), flush=True)
    teacher = ConditionedTeacher(points, teacher_config=teacher_config)
    trav = teacher.trav
    condition = [trav[name] for name in ('safe_margin','slope_max','step_max','interval_free','standable_ratio')]
    cost = teacher.cost(condition)
    payload = teacher.payload(condition, cost)
    payload.update(frame_id='world', source_mesh_sha256=identity['mesh_sha256'])
    temporary = result.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(result)
    atomic_json(manifest, dict(identity=identity, tomogram_sha256=sha(result), source_mesh=str(source),
        output=str(result), frame_id='world', points=len(points), sampling=sampling,
        teacher_condition=condition, metadata=teacher.metadata(),
        sampling_s=sampled-began, total_s=time.perf_counter()-began, planner_cost_threshold=15.))
    print(json.dumps(dict(event='vst_ready', output=str(result), total_s=time.perf_counter()-began)), flush=True)


if __name__ == '__main__':
    main()
