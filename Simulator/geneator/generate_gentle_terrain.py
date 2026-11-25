"""Regenerate the large WFC terrain with half stair grade and <=10 cm risers.

Usage: /home/cjh/miniconda3/envs/pure3d-ptv3/bin/python Simulator/geneator/generate_gentle_terrain.py
Uses native terrain-generator primitives, preserves floor heights and topology,
and enlarges XY module spacing so longer flights have actual floor openings.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def transform_scene(scene, *, grade_factor=.5,width_factor=1.5,max_riser=.1):
    if not 0<grade_factor<1 or width_factor<=1 or max_riser<=0:
        raise ValueError('Expected reduced grade, increased width, positive riser cap')
    cfg=deepcopy(scene['config'])
    # Preserve the same well cells and avoid collisions by increasing spacing.
    # Z, thickness, railing height, capability thresholds and seed are retained.
    spacing=max(1/grade_factor,width_factor)
    cfg['tile_dim_m'][:2]=[v*spacing for v in cfg['tile_dim_m'][:2]]
    cfg['connection_landing_m']=.45*spacing
    cfg['max_step_height_m']=max_riser
    cfg['require_connection_fit']=True
    cfg['spiral_exit_last_tread_only']=True
    cfg['small_step_height_m']=min(cfg['small_step_height_m'],max_riser)
    cells=max(12,2*int(np.ceil(cfg['terrain_relief_m']/cfg['small_step_height_m']))+2)
    cfg['small_step_array_shape']=[cells,cells]
    old_by_id={s['id']:s for s in scene['stairs']}
    for spec in cfg['stairs']:
        old=old_by_id[spec['id']]
        spec['width_m']=old['width_m']*width_factor
        spec['target_riser_m']=max_riser
        rise=old['rise_m']
        if spec['kind']=='ramp':
            if spec['ramp_layout']=='switchback':
                spec['flight_run_m']=(rise/2)/np.tan(old['slope_rad'])/grade_factor
        elif spec['kind']=='spiral':
            radius=(old['inner_radius_m']+old['outer_radius_m'])/2/grade_factor
            spec['inner_radius_m']=radius-spec['width_m']/2
        else:
            flights=2 if spec['kind']=='switchback' else 1
            n=int(np.ceil(rise/flights/max_riser))
            actual_riser=rise/flights/n
            grade=old['riser_m']/old['tread_depth_m']*grade_factor
            spec.update(tread_depth_m=actual_riser/grade,exact_tread_depth=True)
    old_features={s['id']:s for s in scene.get('capability_features',[])}
    for spec in cfg.get('capability_features',[]):
        old=old_features[spec['id']]
        if spec['kind']=='slope':
            spec['slope_rad']=float(np.arctan(np.tan(old['slope_rad'])*grade_factor))
            spec['width_m']=old['width_m']*width_factor
        elif spec['kind']=='step':
            rise=old['total_rise_m'];n=int(np.ceil(rise/max_riser));riser=rise/n
            depth=riser/(old['riser_m']/old['actual_tread_depth_m']*grade_factor)
            spec.update(riser_m=riser,steps=n,tread_depth_m=depth,exact_tread_depth=True,
                        width_m=.65*scene['config']['tile_dim_m'][0]*width_factor)
    footprint=cfg['footprint']
    footprint.update(area_m2=footprint['area_m2']*spacing**2,
        size_xy_m=[v*spacing for v in footprint['size_xy_m']],
        area_ratio=footprint['area_ratio']*spacing**2)
    cfg['geometry_variant']=dict(name='gentle_stairs',grade_factor=grade_factor,
        width_factor=width_factor,max_riser_m=max_riser,xy_module_spacing_factor=spacing,
        note='Grade is rise/tread or ramp rise/run, not angle in degrees. Floor heights unchanged.')
    return cfg


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=HERE/'configs/terrain_gentle_base.json')
    p.add_argument('--output',type=Path,default=ROOT/'datasets/simulation/terrain_gentle_20261124/scene')
    p.add_argument('--gazebo-output',type=Path,default=ROOT/'datasets/simulation/gazebo_terrain_gentle')
    args=p.parse_args();scene=json.loads(args.source.read_text());cfg=transform_scene(scene)
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True);cfg['output']=str(output)
    cfg['geometry_variant'].update(source_scene=str(args.source.resolve()),
        source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest())
    config=output/'generation.config.json';config.write_text(json.dumps(cfg,indent=2)+'\n')
    subprocess.run([sys.executable,str(HERE/'generate_wfc_multifloor.py'),'--resolved',
        '--config',str(config),'--output',str(output)],check=True,cwd=ROOT)
    subprocess.run([sys.executable,str(HERE/'validate_gentle_terrain.py'),
        '--source',str(args.source.resolve()),'--scene',str(output)],check=True,cwd=ROOT)
    subprocess.run(['/usr/bin/python3',str(ROOT/'Simulator/unitree_gazebo/sim/prepare_world.py'),
        '--scene',str(output),'--output',str(args.gazebo_output.resolve())],check=True,cwd=ROOT)


if __name__=='__main__':main()
