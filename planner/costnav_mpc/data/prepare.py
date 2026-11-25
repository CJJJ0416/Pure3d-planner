"""Random field/risk data and a strictly goal-only GPMP schedule."""
import argparse
from pathlib import Path
import json
import hashlib
from time import perf_counter

import numpy as np

from planner.costnav_mpc.control.braking import BrakingQP
from planner.costnav_mpc.configs.defaults import Config,PARENTS,dump
from planner.costnav_mpc.geometry.fields import Scene


def waypoint_stations(length,spacing):
    """Preserve the endpoint and distribute the short tail across all segments.

    Spacing measures arc length, not the straight chord across a curve. Every
    segment is at least spacing unless the whole route is shorter than spacing.
    """
    if not np.isfinite([length,spacing]).all() or length<=0 or spacing<=0:
        raise ValueError('Route length and waypoint spacing must be positive and finite')
    intervals=max(1,int(np.floor(length/spacing+1e-9)))
    return np.linspace(0.,length,intervals+1)[1:]


def schedule(parent_file,cfg=Config()):
    # Deliberately exclude expert time/velocity, candidate labels and reference
    # positions from the training API. GPMP coordinates are used only here.
    with np.load(parent_file) as data:
        start=data['position'][0].copy()
        geometry=data['native_gpmp'].copy()
        end=data['goal'].copy()
    geometry=np.vstack((start,geometry,end))
    geometry[:,2]=start[2]
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(geometry[:,:2],axis=0),axis=1))]
    keep=np.r_[True,np.diff(arc)>1e-6]
    arc,geometry=arc[keep],geometry[keep]
    stations=waypoint_stations(float(arc[-1]),cfg.waypoint_spacing)
    goals=np.column_stack([np.interp(stations,arc,geometry[:,i]) for i in range(3)])
    return dict(start=start,goals=goals,initial_velocity=np.zeros(2),stations=stations,
                arc_gaps=np.diff(np.r_[0.,stations]),
                straight_gaps=np.linalg.norm(np.diff(np.vstack((start,goals))[:,:2],axis=0),axis=1))


def prepare(parents,output,counts=(512,128,128),seed=821111):
    output.mkdir(parents=True,exist_ok=False)
    cfg=Config(seed=seed)
    manifest=json.loads((parents/'manifest.json').read_text())
    report=dict(type='cost_mpc_3m_random_v2',seed=seed,parents=str(parents.resolve()),
                waypoint_spacing_m=cfg.waypoint_spacing,expert_matching_loss=False,
                split_bounds=manifest['split_bounds'],splits={},episodes=[])
    report['parent_sha256']=hashlib.sha256((parents/'manifest.json').read_bytes()).hexdigest()
    report['map_sha256']={s:hashlib.sha256((parents/f'{s}_map.npz').read_bytes()).hexdigest()
                          for s in ('train','validation','test')}
    report['training_arrays']=['patch','query','distance','cost','gradient','gradient_valid']
    report['gpmp_usage']='3 m local-goal schedule only, never a loss target'
    report['waypoint_rule']='balanced GPMP arc-length intervals >= 3 m, except a whole route shorter than 3 m'
    rng=np.random.default_rng(seed)
    brake=BrakingQP(cfg)
    for split,count in zip(('train','validation','test'),counts):
        began=perf_counter()
        scene=Scene(parents/f'{split}_map.npz',cfg)
        eligible=np.argwhere(scene.cost<=cfg.raw_limit)
        rows=[r for r in manifest['routes'] if r['split']==split]
        for row in rows:
            episode=schedule(parents/row['file'],cfg)
            report['episodes'].append(dict(split=split,source=row['file'],start=episode['start'].tolist(),
                goals=episode['goals'].tolist(),initial_velocity=[0.,0.],
                stations=episode['stations'].tolist(),arc_gaps=episode['arc_gaps'].tolist(),
                straight_gaps=episode['straight_gaps'].tolist()))
        goalfields=[scene.goal_field(g) for g in goals]
        static=[]; dynamic=[]; rejected=Counter()
        for index in range(count):
            xy=scene.origin+eligible[rng.integers(len(eligible))]*cfg.resolution
            center=np.r_[xy,.45]
            patch=scene.patch(center)
            query=rng.uniform(-cfg.query_extent,cfg.query_extent,(128,2))
            labels=scene.teacher.query(xy+query)
            distance=np.clip(labels['distance'],-1,1)
            valid=labels['gradient_valid']&(np.abs(labels['distance'])<1)
            static.append(dict(patch=patch.astype(np.float16),query=np.c_[query,np.zeros(128)].astype(np.float32),
                distance=distance,cost=labels['cost'],gradient=labels['gradient'],gradient_valid=valid))
            states=[]
            for _ in range(80):
                if len(states)>=8: break
                q=rng.uniform(-1.8,1.8,2)
                if scene.raw([xy+q])[0]>cfg.raw_limit: continue
                field=goalfields[rng.integers(len(goalfields))]
                grid=np.rint((xy+q-scene.origin)/cfg.resolution).astype(int)
                if not np.all((grid>=0)&(grid<scene.cost.shape)) or not field.reachable[tuple(grid)]: continue
                angle=rng.uniform(-np.pi,np.pi); speed=rng.uniform(0,cfg.speed*.9)
                velocity=speed*np.array([np.cos(angle),np.sin(angle)])
                acceleration=rng.uniform(-.3,.3,2)
                profile=brake.solve(velocity,acceleration)
                if profile is None:
                    rejected['braking_qp_infeasible']+=1; continue
                points=xy+q+profile['offsets']
                samples=np.concatenate([a+np.linspace(0,1,max(2,int(np.linalg.norm(b-a)/.02)+1))[:,None]*(b-a)
                                        for a,b in zip(points[:-1],points[1:])])
                hazard=max(0.,float(scene.raw(samples).max()-cfg.raw_limit))
                remaining=float(field.query([xy+q])[0][0])
                # Include a controlled range of remaining-distance budgets, in
                # addition to exact VST distances, to cover the goal's final metre.
                if len(states)%2==0: remaining=float(rng.uniform(0,1.))
                goalrisk=max(0.,profile['stop_length']-remaining)
                states.append(dict(query=np.r_[q,0.],velocity=velocity,acceleration=acceleration,
                    goal_distance=remaining,risk=np.array([hazard,goalrisk]),stop_length=profile['stop_length']))
            if states:
                # Each window owns its own states, retained with its spatial split.
                dynamic.append(dict(patch=patch.astype(np.float16),states=states))
            if (index+1)%64==0:
                print(split,index+1,'/',count,'dynamic states',sum(len(d['states']) for d in dynamic),flush=True)
        arrays={k:np.asarray([r[k] for r in static]) for k in static[0]}
        np.savez_compressed(output/f'{split}_static.npz',**arrays)
        entries=[(i,s) for i,d in enumerate(dynamic) for s in d['states']]
        dynamic_arrays={k:np.asarray([s[k] for _,s in entries],dtype=np.float32) for k in entries[0][1]}
        np.savez_compressed(output/f'{split}_speed.npz',
            patches=np.asarray([d['patch'] for d in dynamic]),window=np.asarray([i for i,_ in entries]),**dynamic_arrays)
        report['splits'][split]=dict(windows=count,queries=count*128,speed_states=len(entries),
            graph_prepare_s=scene.graph_seconds,seconds=perf_counter()-began,rejected=dict(rejected))
        dump(output/'manifest.json',report)
    report['complete']=True
    dump(output/'manifest.json',report)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parents',type=Path,default=PARENTS)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--windows',type=int,nargs=3,default=[512,128,128])
    a=p.parse_args(); prepare(a.parents,a.output,a.windows)


if __name__=='__main__': main()
