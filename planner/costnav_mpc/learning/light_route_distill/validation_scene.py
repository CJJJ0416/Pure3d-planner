"""Generate independent gentle GT geometry, never a Gazebo world or process."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from .config import ROOT, Config, save, sha


def prepare(output, seed=Config().validation_seed, build_map=False):
    output = Path(output).resolve(); output.mkdir(parents=True, exist_ok=True)
    here = ROOT/'Simulator/geneator'
    sys.path[:0] = [str(here), str(ROOT/'datasets/cache/wfc_runtime'), str(here/'terrain-generator')]
    from wfc_randomization import sample_scene
    from wfc_connections import build_connection
    from wfc_capability_features import build_features
    from generate_gentle_terrain import transform_scene
    template = here/'configs/terrain_gentle_base.json'
    source = json.loads(template.read_text()); cfg = source['config']; cfg['seed'] = seed
    cfg = sample_scene(cfg)
    records = [build_connection(cfg, spec)[1] for spec in cfg['stairs']]
    _, features = build_features(cfg)
    gentle = transform_scene(dict(config=cfg, stairs=records, capability_features=features))
    scene = output/'scene'; scene.mkdir(exist_ok=True)
    gentle['output'] = str(scene)
    save(scene/'generation.config.json', gentle)
    command = [sys.executable, str(here/'generate_wfc_multifloor.py'), '--resolved', '--config',
               str(scene/'generation.config.json'), '--output', str(scene), '--cache-dir', str(output/'tile_cache')]
    if not (scene/'scene.json').exists():
        subprocess.run(command, check=True, cwd=ROOT)
    actual = json.loads((scene/'scene.json').read_text())
    if actual['seed'] != seed:
        raise ValueError('Validation scene seed mismatch')
    save(output/'provenance.json', dict(seed=seed, source_sha256=sha(template), generator='native terrain-generator WFC',
         geometry_variant='gentle', role='validation_only', gazebo_started=False, map_ready=False))
    if build_map:
        subprocess.run([sys.executable, '-m', 'common.planning.prepare_vst_reference', '--scene', str(scene)], check=True, cwd=ROOT)
        info = json.loads((output/'provenance.json').read_text())
        info.update(map_ready=True, map_sha256=sha(output/'global_reference/vst_nominal.pickle'))
        save(output/'provenance.json', info)
    return output/'global_reference/vst_nominal.pickle'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=Config().validation_seed)
    parser.add_argument('--build-map', action='store_true')
    args = parser.parse_args(); prepare(args.output, args.seed, args.build_map)
