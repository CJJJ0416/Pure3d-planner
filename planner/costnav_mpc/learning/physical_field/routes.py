"""Python 3.10 worker for the existing native VST A* + GPMP libraries."""
import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import pickle
import sys

import numpy as np

from common.mapping.tomogram import Tomogram
from common.planning.gpmp_teacher import GPMPEngine
from .config import Config,DEFAULT_MAP,DEFAULT_SCENE,dump
from .splits import assign,ownership,SPLITS,rectangle


def arc(xyz):return np.r_[0.,np.linalg.norm(np.diff(xyz,axis=0),axis=1).cumsum()]


def audit(points,layers,tomo,start,goal,cfg):
    if points is None or len(points)<2:return None,'gpmp_failed'
    points=points.copy();points[:,:2]=tomo.origin+points[:,:2]*tomo.resolution
    body_start=tomo.xyz([start])[0]+[0.,0.,cfg.body_height]
    body_goal=tomo.xyz([goal])[0]+[0.,0.,cfg.body_height]
    if np.linalg.norm(points[-1,:2]-body_goal[:2])>.16:return None,'goal_xy_shift'
    if abs(points[-1,2]-body_goal[2])>.22:return None,'goal_height_shift'
    points=np.vstack((body_start,points));layers=np.r_[start[0],layers]
    s=arc(points);keep=np.r_[True,np.diff(s)>1e-7];points,layers,s=points[keep],layers[keep],s[keep]
    if s[-1]<.7:return None,'route_too_short'
    stations=np.linspace(0,s[-1],int(np.ceil(s[-1]/.05))+1)
    dense=np.stack([np.interp(stations,s,points[:,axis]) for axis in range(3)],axis=1)
    segment=(np.searchsorted(s,stations,side='right')-1).clip(0,len(s)-2)
    xy=np.rint((dense[:,:2]-tomo.origin)/tomo.resolution).astype(int)
    if not ((xy>=0)&(xy<tomo.cost.shape[1:])).all():return None,'outside_grid'
    hints=np.stack((layers[segment],layers[segment+1]));hints=hints.clip(0,len(tomo.cost)-1)
    height=tomo.ground[hints,xy[:,0],xy[:,1]]+cfg.body_height
    cost=tomo.cost[hints,xy[:,0],xy[:,1]]
    error=np.abs(height-dense[:,2])
    good=np.isfinite(height)&np.isfinite(cost)&(cost>=0)&(cost<=cfg.cost_limit)&(error<=.22)
    valid_samples=good.any(0)
    if valid_samples.mean()<.8:return None,'dense_cost_or_same_layer_support'
    # GPMP is a query schedule, not an imitation target. Record invalid samples
    # and later exclude every window touching them. Never lower the cost gate.
    height_ok=np.isfinite(height)&(error<=.22)
    choice=np.argmin(np.where(good,error,np.where(height_ok,error+100,np.inf)),axis=0)
    selected=hints[choice,np.arange(len(dense))]
    physical=np.c_[tomo.origin+xy*tomo.resolution,tomo.ground[selected,xy[:,0],xy[:,1]]+cfg.body_height]
    jumps=np.r_[False,np.abs(np.diff(physical[:,2]))>cfg.max_step+1e-6]
    valid_samples &= ~jumps
    return dict(gpmp_xyz=points.astype(np.float32),gpmp_layers=layers.astype(np.int32),
                stations=stations.astype(np.float32),physical_xyz=physical.astype(np.float32),
                physical_layers=selected.astype(np.int32),valid_samples=valid_samples,body_start=body_start,body_goal=body_goal,
                endpoint_height_error_m=np.array([abs(points[0,2]-body_start[2]),abs(points[-1,2]-body_goal[2])])),None


def run(args):
    cfg=Config();out=args.output;out.mkdir(parents=True,exist_ok=True);(out/'routes').mkdir(exist_ok=True)
    scene=json.loads(args.scene.read_text());allocation=assign(scene,cfg.seed);tomo=Tomogram.read(args.map)
    with args.map.open('rb') as f:payload=pickle.load(f)
    owner,entity=ownership(tomo,scene,allocation,cfg.seed)
    np.save(out/'owner.npy',owner);np.save(out/'entity.npy',entity)
    manifest=(json.loads((out/'routes.json').read_text()) if args.augment_pairs else
              dict(map=str(args.map.resolve()),scene=str(args.scene.resolve()),allocation=allocation,
                   native_dir=str(args.native_dir),routes=[],failures={},complete=False))
    manifest['complete']=False
    rng=np.random.default_rng(cfg.seed+(1000 if args.augment_pairs else 0));failures=Counter(manifest['failures'])
    def save(engine,local,low,start,goal,split,kind,connector,pair=None):
        points,layers=engine.route(start,goal);data,reason=audit(points,layers,local,start,goal,cfg)
        if reason:failures[reason]+=1;return None
        suffix=np.asarray(engine.engine.get_debug_path(),np.int32).reshape(-1,3)
        local_cells=np.vstack((start,suffix))
        costs=local.cost[tuple(local_cells.T)]
        if not np.all(np.isfinite(costs)&(costs>=0)&(costs<=cfg.cost_limit)):
            failures['native_astar_above_gate']+=1;return None
        if pair is not None and not data['valid_samples'][data['stations']<=3.05].all():
            failures['pair_first_3m_not_valid']+=1;return None
        cells=np.vstack((start,suffix));cells[:,1:]+=low
        name=f'routes/route_{len(manifest["routes"]):04d}.npz';np.savez_compressed(out/name,**data,astar_cells=cells)
        record=dict(id=len(manifest['routes']),file=name,split=split,kind=kind,connector=connector,
                    pair_group=pair,body_start=np.asarray(data['body_start']).tolist(),body_goal=np.asarray(data['body_goal']).tolist(),
                    length_m=float(arc(data['gpmp_xyz'])[-1]),delta_z_m=float(data['body_goal'][2]-data['body_start'][2]),
                    gpmp_valid_fraction=float(data['valid_samples'].mean()),invalid_gpmp_samples=int((~data['valid_samples']).sum()))
        manifest['routes'].append(record);manifest['failures']=dict(failures);dump(out/'routes.json',manifest)
        return record
    for si,stair in enumerate(scene['stairs']):
        split=allocation[stair['id']]
        if split=='excluded':continue
        domain=np.any(entity==si,axis=0)
        if not domain.any():continue
        cells=np.argwhere(domain);low=np.maximum(cells.min(0)-4,0);high=np.minimum(cells.max(0)+5,tomo.cost.shape[1:])
        block=(slice(None),slice(low[0],high[0]),slice(low[1],high[1]));field=np.array(payload['data'][(slice(None),)+block],copy=True)
        allowed=owner[block]==SPLITS.index(split)
        field[0][~allowed]=50.;field[3][~allowed]=np.nan
        local=Tomogram(field[0],field[3],tomo.origin+low*tomo.resolution,tomo.resolution)
        cropped=dict(payload,data=field)
        engine=GPMPEngine(cropped,(slice(None),)*3,args.native_dir,body_height=cfg.body_height)
        ids=np.argwhere(local.admitted);xyz=local.xyz(ids);_,unique=np.unique(np.round(xyz,3),axis=0,return_index=True);ids,xyz=ids[unique],xyz[unique]
        floors={v['floor']:v['z_m'] for v in scene['floors']};bottom,top=floors[stair['from_floor']],floors[stair['to_floor']]
        in_roi,_=rectangle(xyz[:,:2],stair,padding=1.5)
        lower=np.flatnonzero(in_roi&(abs(xyz[:,2]-bottom)<.15));upper=np.flatnonzero(in_roi&(abs(xyz[:,2]-top)<.15))
        totals=Counter()
        if len(lower) and len(upper):
            for attempt in range(0 if args.augment_pairs else args.attempts):
                a=int(rng.choice(lower));b=int(rng.choice(upper));forward=(attempt%2==0)
                start,goal=(ids[a],ids[b]) if forward else (ids[b],ids[a]);kind='up' if forward else 'down'
                if totals[kind]>=args.routes_per_direction:continue
                row=save(engine,local,low,start,goal,split,kind,stair['id'])
                if row:totals[kind]+=1
                if totals['up']>=args.routes_per_direction and totals['down']>=args.routes_per_direction:break
            # Actual same-XY goals at two supported levels, never fabricated by adding Z.
            by_xy={}
            for idx in lower:by_xy.setdefault(tuple(ids[idx,1:]),[None,None])[0]=int(idx)
            for idx in upper:
                if tuple(ids[idx,1:]) in by_xy:by_xy[tuple(ids[idx,1:])][1]=int(idx)
            pairs=[v for v in by_xy.values() if None not in v]
            middle=np.flatnonzero(in_roi&(abs(xyz[:,2]-(bottom+top)/2)<.075))
            groups=len({r['pair_group'] for r in manifest['routes'] if r.get('connector')==stair['id'] and r.get('pair_group')})
            if pairs and len(middle):
                for attempt in range(args.attempts):
                    a,b=pairs[int(rng.integers(len(pairs)))];start=ids[int(rng.choice(middle))]
                    name=f'{stair["id"]}_pair_{groups}'
                    before=len(manifest['routes'])
                    rows=[save(engine,local,low,start,ids[target],split,'height_pair',stair['id'],name) for target in (a,b)]
                    if all(row is not None for row in rows):groups+=1
                    else:
                        # Keep successful native routes as ordinary up/down data, not a false pair.
                        for row in manifest['routes'][before:]:
                            row['pair_group']=None;row['kind']='up' if row['delta_z_m']>0 else 'down'
                    if groups>=args.pairs_per_connector:break
        print(json.dumps(dict(connector=stair['id'],routes=len(manifest['routes']),pairs=groups if len(lower) and len(upper) else 0)),flush=True)
        del engine;gc.collect()
    # Flat and detour examples use the same native optimizer, without any area gate.
    for split_id,split in (() if args.augment_pairs else enumerate(SPLITS)):
        candidates=np.argwhere(tomo.admitted&(owner==split_id));positions=tomo.xyz(candidates)
        flat=np.abs(positions[:,2,None]-np.array([f['z_m'] for f in scene['floors']])[None]).min(1)<.1
        candidates,positions=candidates[flat],positions[flat]
        counts=Counter()
        for attempt in range(args.attempts*3):
            at=int(rng.integers(len(candidates)));start=candidates[at];p=positions[at]
            distance=np.linalg.norm(positions[:,:2]-p[:2],axis=1)
            pool=np.flatnonzero((distance>1.5)&(distance<6.)&(abs(positions[:,2]-p[2])<.08))
            if not len(pool):continue
            goal=candidates[int(rng.choice(pool))]
            low=np.maximum(np.minimum(start[1:],goal[1:])-16,0);high=np.minimum(np.maximum(start[1:],goal[1:])+17,tomo.cost.shape[1:])
            block=(slice(None),slice(low[0],high[0]),slice(low[1],high[1]));field=np.array(payload['data'][(slice(None),)+block],copy=True)
            allowed=owner[block]==split_id;field[0][~allowed]=50.;field[3][~allowed]=np.nan
            local=Tomogram(field[0],field[3],tomo.origin+low*tomo.resolution,tomo.resolution)
            engine=GPMPEngine(dict(payload,data=field),(slice(None),)*3,args.native_dir,body_height=cfg.body_height)
            points,layers=engine.route(start-[0,*low],goal-[0,*low]);data,reason=audit(points,layers,local,start-[0,*low],goal-[0,*low],cfg)
            if reason:failures[reason]+=1;del engine;continue
            chord=np.linalg.norm(data['body_goal'][:2]-data['body_start'][:2]);length=arc(data['gpmp_xyz'])[-1]
            kind='detour' if length>1.15*chord else 'flat'
            if np.ptp(data['physical_xyz'][:,2])>.12 or counts[kind]>=args.flat_per_kind:del engine;continue
            # Save this already-computed result without a second optimization call.
            name=f'routes/route_{len(manifest["routes"]):04d}.npz'
            suffix=np.asarray(engine.engine.get_debug_path(),np.int32).reshape(-1,3);cells=np.vstack((start-[0,*low],suffix))
            astar_cost=local.cost[tuple(cells.T)]
            if not (np.isfinite(astar_cost)&(astar_cost>=0)&(astar_cost<=cfg.cost_limit)).all():
                failures['native_astar_above_gate']+=1;del engine;continue
            cells[:,1:]+=low
            np.savez_compressed(out/name,**data,astar_cells=cells)
            manifest['routes'].append(dict(id=len(manifest['routes']),file=name,split=split,kind=kind,connector=None,pair_group=None,
                body_start=data['body_start'].tolist(),body_goal=data['body_goal'].tolist(),length_m=float(length),delta_z_m=float(data['body_goal'][2]-data['body_start'][2])))
            counts[kind]+=1;del engine
            if counts['flat']>=args.flat_per_kind and counts['detour']>=args.flat_per_kind:break
        print(json.dumps(dict(split=split,flat_routes=dict(counts))),flush=True)
    manifest.update(failures=dict(failures),complete=True);dump(out/'routes.json',manifest)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--map',type=Path,default=DEFAULT_MAP)
    p.add_argument('--scene',type=Path,default=DEFAULT_SCENE);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--native-dir',type=Path,default=Path('/home/cjh/glocal-nav2/install/global_planner/lib/global_planner/native'))
    p.add_argument('--attempts',type=int,default=250);p.add_argument('--augment-pairs',action='store_true')
    p.add_argument('--routes-per-direction',type=int,default=2);p.add_argument('--pairs-per-connector',type=int,default=8)
    p.add_argument('--flat-per-kind',type=int,default=8);run(p.parse_args())
