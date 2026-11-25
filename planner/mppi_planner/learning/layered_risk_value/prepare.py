"""Build the review-first GT pilot. Never starts training or online processes."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from common.planning.native_vst import native_log
from common.mapping.tomogram import Tomogram
from .config import Config,DEFAULT_MAP,DEFAULT_SCENE,dump
from .geometry import crop,build,validate_edges
from .labels import risk,values,sample_queries,LabelCache
from .splits import SPLITS


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def query_labels(graph,labels,remaining,approach,ids,rng):
    refs=np.c_[ids,ids].astype(np.int32);fraction=np.zeros(len(ids),np.float32)
    for i,node in enumerate(ids):
        neighbors=graph.geometry.indices[graph.geometry.indptr[node]:graph.geometry.indptr[node+1]]
        if len(neighbors) and rng.random()<.25:
            refs[i,1]=int(rng.choice(neighbors));fraction[i]=rng.uniform(.1,.9)
    a,b=refs.T;f=fraction
    xyz=(1-f[:,None])*graph.xyz[a]+f[:,None]*graph.xyz[b]
    interpolate=lambda value:(1-f)*value[a]+f*value[b]
    direction=(1-f[:,None])*labels['direction'][a]+f[:,None]*labels['direction'][b]
    norm=np.linalg.norm(direction,axis=1);direction/=np.maximum(norm[:,None],1e-8)
    direction_valid=labels['direction_valid'][a]&labels['direction_valid'][b]&(norm>.1)
    qab=np.asarray(graph.valid[a,b]).reshape(-1);qba=np.asarray(graph.valid[b,a]).reshape(-1)
    forward=np.where(qab>0,qab,np.inf);backward=np.where(qba>0,qba,np.inf)
    goal_values=[]
    for rem in remaining:
        with np.errstate(invalid='ignore'):
            at_b=(1-f)*forward+rem[b];at_a=f*backward+rem[a]
        result=np.minimum(at_b,at_a);result[a==b]=rem[a[a==b]];goal_values.append(result)
    with np.errstate(invalid='ignore'):
        approach_query=np.minimum(approach[a]+f*forward,approach[b]+(1-f)*backward)
    approach_query[a==b]=approach[a[a==b]]
    return dict(query_refs=refs,query_fraction=f,query_xyz=xyz.astype(np.float32),
                target_cost=interpolate(labels['cost']).astype(np.float32),
                target_distance=interpolate(labels['distance']).astype(np.float32),
                target_direction=direction.astype(np.float32),direction_valid=direction_valid,
                target_value=np.asarray(goal_values,np.float32),target_approach=approach_query.astype(np.float32))


def candidate_windows(bank,root,rng):
    pools={}
    for row in bank['routes']:pools.setdefault((row['split'],row['kind']),[]).append(row)
    for key,rows in pools.items():
        rng.shuffle(rows);choices=[]
        if key[1]=='height_pair':
            groups={}
            for row in rows:
                if row.get('pair_group'):groups.setdefault(row['pair_group'],[]).append(row)
            names=list(groups);rng.shuffle(names)
            for name in names:
                pair=groups[name]
                if len(pair)!=2:continue
                for row in sorted(pair,key=lambda r:r['body_goal'][2]):choices.append((row,0,False))
        else:
            for row in rows:
                with np.load(root/row['file']) as r:
                    stations=r['stations'];length=float(stations[-1]);indices=np.arange(0,max(length-.8,.01),.3)
                    if key[1] in ('up','down'):
                        z=r['physical_xyz'][:,2];a=np.searchsorted(stations,indices).clip(max=len(z)-1)
                        b=np.searchsorted(stations,np.minimum(indices+3.,length)).clip(max=len(z)-1)
                        sign=1 if key[1]=='up' else -1
                        indices=indices[(z[b]-z[a])*sign>=.10]
                rng.shuffle(indices)
                for at in indices:choices.append((row,float(at),False))
            rng.shuffle(choices)
        pools[key]=choices
    return pools


def make_window(tomo,owner,row,station,occlude,root,rng,cfg,cache=None):
    with np.load(root/row['file']) as data:
        stations=data['stations'];physical=data['physical_xyz'];gpmp=data['gpmp_xyz']
        index=int(np.argmin(abs(stations-station)));state=physical[index].copy()
        if station==0:state=np.asarray(row['body_start'],np.float32)
        goal_ids=[int(np.argmin(abs(stations-min(stations[index]+d,stations[-1])))) for d in cfg.horizon_distances]
        if 'valid_samples' in data and not data['valid_samples'][index:max(goal_ids)+1].all():
            raise ValueError('gpmp_schedule_segment_above_gate_or_wrong_height')
        requested=physical[goal_ids].copy()
        gpmp_arc=np.r_[0.,np.linalg.norm(np.diff(gpmp,axis=0),axis=1).cumsum()]
        exact_goal=np.stack([np.interp(stations[goal_ids],gpmp_arc,gpmp[:,axis]) for axis in range(3)],axis=1)
    local,low=crop(tomo,state,allowed=owner==SPLITS.index(row['split']),cfg=cfg)
    if occlude:
        xy=local.origin+np.moveaxis(np.indices(local.cost.shape[1:]),0,-1)*local.resolution
        toward=requested[-1,:2]-state[:2];toward/=max(np.linalg.norm(toward),1e-8)
        along=(xy-state[:2])@toward
        mask=(along>=.35)&(along<=.55)
        local.cost[:,mask]=np.nan;local.ground[:,mask]=np.nan
    graph=build(local,cfg);validate_edges(graph,cfg)
    start=graph.match(state)
    if start<0 or graph.valid.indptr[start]==graph.valid.indptr[start+1]:raise ValueError('start_not_connected')
    # Bind to the selected physical layer instead of the permissive native +/-0.5 m matcher.
    goals=np.array([graph.match(p) for p in requested],np.int32)
    goal_xyz=requested.copy()
    for i,node in enumerate(goals):
        if node>=0:goal_xyz[i]=graph.xyz[node]
    if cache is None:
        labels=risk(graph,cfg);remaining,approach=values(graph,start,goals);cache_key=None
    else:labels,remaining,approach,cache_key=cache.labels(graph,start,goals)
    ids=sample_queries(graph,start,rng,cfg);q=query_labels(graph,labels,remaining,approach,ids,rng)
    coo=graph.geometry.tocoo();edge=np.vstack((coo.row,coo.col)).astype(np.int64)
    edge_valid=(np.asarray(graph.valid[coo.row,coo.col]).reshape(-1)>0).astype(np.float32)
    physical_id=np.c_[graph.representative[:,1:]+low,np.rint((graph.xyz[:,2]-cfg.body_height)*10000).astype(np.int32)]
    result=dict(raw_cost=local.cost,raw_ground=local.ground,origin=local.origin,resolution=np.float32(local.resolution),
                alias=graph.alias,representative=graph.representative,physical_id=physical_id.astype(np.int32),
                node_xyz=graph.xyz,node_cost=graph.cost,edge_index=edge,edge_valid=edge_valid,
                geometry_length=coo.data.astype(np.float32),valid_edges=np.vstack((graph.source,graph.target)).astype(np.int32),
                valid_weight=graph.valid[graph.source,graph.target].A1.astype(np.float32),
                start_xyz=graph.xyz[start],start_node=np.int32(start),goal_xyz=goal_xyz,requested_goal_xyz=requested,
                gpmp_goal_xyz=exact_goal.astype(np.float32),goal_stations_m=stations[goal_ids],
                goal_nodes=goals,node_value=remaining,node_approach=approach,
                node_distance=labels['distance'],node_direction=labels['direction'],node_direction_valid=labels['direction_valid'],
                gpmp_xyz=gpmp.astype(np.float32),**q)
    meta=dict(source_route=row['id'],split=row['split'],kind=row['kind'],connector=row['connector'],
              pair_group=row.get('pair_group'),route_station_m=float(stations[index]),scenario='approach_gap' if occlude else 'full',
              start_xyz=graph.xyz[start].tolist(),goal_xyz=goal_xyz.tolist(),goal_nodes=goals.tolist(),
              reachable_goals=[bool(n>=0 and np.isfinite(remaining[i,start])) for i,n in enumerate(goals)],
              nodes=len(graph.xyz),edges=len(graph.source),geometry_edges=len(coo.row),
              nonzero_delta_z_queries=int((abs(q['query_xyz'][:,2]-graph.xyz[start,2])>.025).sum()),
              interpolated_queries=int((q['query_refs'][:,0]!=q['query_refs'][:,1]).sum()),
              direction_labels=int(q['direction_valid'].sum()),queries=len(ids),label_cache_key=cache_key)
    return result,meta


def prepare(args):
    cfg=Config();root=args.output;root.mkdir(parents=True,exist_ok=True)
    if args.windows<300 or args.windows%150:
        raise ValueError('Use 300 pilot windows or a multiple of 150 for balanced paired groups')
    reviewed=None
    if args.windows>300:
        if not args.reviewed_pilot or not args.reviewed_manifest_sha256:
            raise ValueError('Review the 300-window pilot before expanding. Supply its manifest path and reviewed SHA256.')
        if sha(args.reviewed_pilot)!=args.reviewed_manifest_sha256:raise ValueError('Reviewed pilot hash mismatch')
        reviewed=json.loads(args.reviewed_pilot.read_text())
        if not reviewed.get('complete') or reviewed['actual_windows']!=300:raise ValueError('Expected a completed 300-window pilot')
        if reviewed['map_sha256']!=sha(args.map):raise ValueError('Reviewed pilot uses a different GT map')
        checked=json.loads((args.reviewed_pilot.parent/'validation.json').read_text())
        if not checked['passed'] or checked.get('manifest_sha256')!=sha(args.reviewed_pilot):raise ValueError('Reviewed pilot validation is stale')
    manifest_path=root/'manifest.json'
    if manifest_path.exists():
        saved=json.loads(manifest_path.read_text())
        if saved.get('complete') and not args.rebuild_windows:raise ValueError('Dataset already complete. Use validate/review or a new output folder.')
    if not (root/'routes.json').is_file() or not json.loads((root/'routes.json').read_text()).get('complete'):
        env=os.environ.copy();env['PYTHONPATH']=str(Path.cwd())+os.pathsep+env.get('PYTHONPATH','')
        with (root/'native_routes.log').open('a') as log:
            scale=max(1,args.windows//300)
            subprocess.run(['/usr/bin/python3','-m','planner.mppi_planner.learning.layered_risk_value.routes',
                            '--map',str(args.map),'--scene',str(args.scene),'--output',str(root),
                            '--attempts',str(250*scale),'--routes-per-direction',str(2*scale),
                            '--pairs-per-connector',str(8*scale),'--flat-per-kind',str(8*scale)],
                           env=env,stdout=log,stderr=log,check=True)
    bank=json.loads((root/'routes.json').read_text());tomo=Tomogram.read(args.map);owner=np.load(root/'owner.npy')
    rng=np.random.default_rng(cfg.seed);pools=candidate_windows(bank,root,rng)
    cache=LabelCache(root/'label_cache',cfg)
    report=dict(type='layered_risk_value_gt_v1',config=cfg.record(),map=str(args.map.resolve()),map_sha256=sha(args.map),
                scene_sha256=sha(args.scene),routes_sha256=sha(root/'routes.json'),seed=cfg.seed,allocation=bank['allocation'],
                frame='world',stage='pilot_data_review' if args.windows==300 else 'full_gt_data',training_started=False,approval_required_before_training=True,
                reviewed_pilot_sha256=args.reviewed_manifest_sha256 if reviewed else None,
                cost_semantics=dict(gt_gate=15.,gt_scale=50.,online_gate=.8,online_input_used=False),
                gpmp_usage='3D state/goal schedule only. No path or velocity imitation loss.',windows=[],failures={},complete=False)
    report['generator_sha256']={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')
                                if p.name in ('prepare.py','geometry.py','labels.py','splits.py','config.py','routes.py')}
    (root/'windows').mkdir(exist_ok=True);failures=Counter();counts=Counter();seen={s:set() for s in SPLITS}
    target_split=dict(train=round(args.windows*.6),validation=round(args.windows*2/15));target_split['test']=args.windows-sum(target_split.values())
    for split in SPLITS:
        for kind in ('flat','detour','up','down','height_pair'):
            target=target_split[split]//5;pool=pools.get((split,kind),[])
            accepted=0
            with native_log(root/f'window_native_{split}_{kind}.log'):
                for row,station,_ in pool:
                    if accepted>=target:break
                    variants=(False,True) if kind!='height_pair' and accepted%7==0 and target-accepted>=2 else (False,)
                    for occlude in variants:
                        try:arrays,meta=make_window(tomo,owner,row,station,occlude,root,rng,cfg,cache)
                        except (ValueError,IndexError) as error:failures[str(error)]+=1;continue
                        keys={tuple(k) for k in arrays['physical_id']}
                        if any(keys&seen[s] for s in SPLITS if s!=split):raise RuntimeError('Physical input surfaces leak across splits')
                        seen[split].update(keys)
                        index=len(report['windows']);name=f'windows/{index:04d}.npz';np.savez_compressed(root/name,**arrays)
                        meta.update(id=index,file=name,sha256=sha(root/name));report['windows'].append(meta)
                        accepted+=1;counts[(split,kind)]+=1
                        if accepted>=target:break
            report['failures']=dict(failures);dump(manifest_path,report)
            print(json.dumps(dict(split=split,kind=kind,accepted=accepted,target=target,available=len(pool)),ensure_ascii=False),flush=True)
    n=sum(w['queries'] for w in report['windows']);nonzero=sum(w['nonzero_delta_z_queries'] for w in report['windows'])
    report.update(counts={f'{s}/{k}':v for (s,k),v in counts.items()},failures=dict(failures),
                  actual_windows=len(report['windows']),nonzero_delta_z_fraction=nonzero/max(n,1),
                  label_cache=dict(hits=cache.hits,misses=cache.misses),
                  split_input_physical_nodes={s:len(v) for s,v in seen.items()},split_physical_overlap=0)
    report['complete']=len(report['windows'])==args.windows and nonzero/max(n,1)>=.4
    report['data_review_ready']=report['complete'];dump(manifest_path,report)
    if not report['complete']:raise RuntimeError(f'Pilot incomplete: {len(report["windows"])}/{args.windows} windows, nonzero Z fraction {nonzero/max(n,1):.3f}. See manifest failures.')
    print(json.dumps(dict(complete=True,windows=len(report['windows']),nonzero_z=nonzero/n,manifest_sha256=sha(manifest_path))),flush=True)
