"""System-Python worker: retain audited native routes, supplement flat queries.

Each new GPMP query runs in its own child, so a native optimizer stall does not
hold the whole dataset. There is no substitute optimizer or altered cost gate.
"""
import argparse
from collections import Counter
import json
import multiprocessing as mp
from pathlib import Path
import pickle
import time
import numpy as np
from common.mapping.tomogram import Tomogram
from common.planning.gpmp_teacher import GPMPEngine
from planner.costnav_mpc.learning.physical_field.routes import audit,arc
from planner.costnav_mpc.learning.physical_field.config import Config,DEFAULT_MAP,DEFAULT_SCENE,dump
from planner.costnav_mpc.learning.physical_field.splits import SPLITS


def query(connection,field,payload,origin,resolution,start,goal,native):
    try:
        cfg=Config();local=Tomogram(field[0],field[3],origin,resolution)
        engine=GPMPEngine(dict(payload,data=field),(slice(None),)*3,native,body_height=cfg.body_height)
        points,layers=engine.route(start,goal);data,reason=audit(points,layers,local,start,goal,cfg)
        if reason:connection.send((None,reason));return
        suffix=np.asarray(engine.engine.get_debug_path(),np.int32).reshape(-1,3);cells=np.vstack((start,suffix))
        cost=local.cost[tuple(cells.T)]
        if not (np.isfinite(cost)&(cost>=0)&(cost<=cfg.cost_limit)).all():connection.send((None,'native_astar_above_gate'));return
        data['astar_cells']=cells;connection.send((data,None))
    except Exception as error:connection.send((None,type(error).__name__+':'+str(error)))
    finally:connection.close()


def main(args):
    root=args.output;cfg=Config();bank=json.loads((root/'routes.json').read_text());tomo=Tomogram.read(args.map)
    with args.map.open('rb') as stream:payload=pickle.load(stream)
    owner=np.load(root/'owner.npy');scene=json.loads(args.scene.read_text());rng=np.random.default_rng(cfg.seed+2000)
    pair_counts=Counter(r['pair_group'] for r in bank['routes'] if r.get('pair_group'))
    for row in bank['routes']:
        if row.get('pair_group') and pair_counts[row['pair_group']]!=2:
            row['pair_group']=None;row['kind']='up' if row['delta_z_m']>0 else 'down'
    original=len(bank['routes']);failures=Counter(bank.get('failures',{}));context=mp.get_context('fork')
    goals=dict(train=80,validation=24,test=40)
    for split_id,split in enumerate(SPLITS):
        ids=np.argwhere(tomo.admitted&(owner==split_id));positions=tomo.xyz(ids)
        floor=np.array([f['z_m'] for f in scene['floors']]);keep=abs(positions[:,2,None]-floor).min(1)<.1
        ids,positions=ids[keep],positions[keep]
        counts=Counter(r['kind'] for r in bank['routes'] if r['split']==split and r['kind'] in ('flat','detour'))
        for attempt in range(4000):
            if counts['flat']>=goals[split] and counts['detour']>=goals[split]:break
            a=int(rng.integers(len(ids)));start=ids[a];position=positions[a]
            distance=np.linalg.norm(positions[:,:2]-position[:2],axis=1)
            candidates=np.flatnonzero((distance>1.5)&(distance<6)&(abs(positions[:,2]-position[2])<.08))
            if not len(candidates):continue
            goal=ids[int(rng.choice(candidates))];low=np.maximum(np.minimum(start[1:],goal[1:])-16,0)
            high=np.minimum(np.maximum(start[1:],goal[1:])+17,tomo.cost.shape[1:]);block=(slice(None),slice(low[0],high[0]),slice(low[1],high[1]))
            field=np.array(payload['data'][(slice(None),)+block],copy=True);allowed=owner[block]==split_id
            field[0][~allowed]=50.;field[3][~allowed]=np.nan
            receiver,sender=context.Pipe(duplex=False)
            worker=context.Process(target=query,args=(sender,field,payload,tomo.origin+low*tomo.resolution,tomo.resolution,
                                                      start-[0,*low],goal-[0,*low],args.native_dir))
            worker.start();sender.close()
            if receiver.poll(args.timeout):
                try:data,reason=receiver.recv()
                except EOFError:data,reason=None,'native_child_exit'
            else:data,reason=None,'native_query_timeout'
            if worker.is_alive():worker.terminate()
            worker.join();receiver.close()
            if reason:failures[reason]+=1;continue
            length=float(arc(data['gpmp_xyz'])[-1]);chord=float(np.linalg.norm(data['body_goal'][:2]-data['body_start'][:2]))
            kind='detour' if length>1.15*chord else 'flat'
            if np.ptp(data['physical_xyz'][:,2])>.12 or counts[kind]>=goals[split]:continue
            data['astar_cells'][:,1:]+=low;name=f'routes/route_{len(bank["routes"]):04d}.npz';np.savez_compressed(root/name,**data)
            bank['routes'].append(dict(id=len(bank['routes']),file=name,split=split,kind=kind,connector=None,pair_group=None,
                 body_start=data['body_start'].tolist(),body_goal=data['body_goal'].tolist(),length_m=length,
                 delta_z_m=float(data['body_goal'][2]-data['body_start'][2])))
            counts[kind]+=1;bank['failures']=dict(failures);dump(root/'routes.json',bank)
            if sum(counts.values())%10==0:print(json.dumps(dict(split=split,counts=dict(counts),attempt=attempt)),flush=True)
        if counts['flat']<goals[split] or counts['detour']<goals[split]:raise RuntimeError(f'Native route quota incomplete for {split}: {counts}')
    bank.update(complete=True,failures=dict(failures),continuation=dict(retained_native_routes=original,
        reason='Prior generator terminated during native GPMP query. Audited cache retained.',flat_query_timeout_s=args.timeout,
        flat_seed=cfg.seed+2000,quotas=goals))
    dump(root/'routes.json',bank);print(json.dumps(dict(complete=True,native_routes=len(bank['routes']))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--map',type=Path,default=DEFAULT_MAP);p.add_argument('--scene',type=Path,default=DEFAULT_SCENE)
    p.add_argument('--native-dir',type=Path,default=Path('/home/cjh/glocal-nav2/install/global_planner/lib/global_planner/native'))
    p.add_argument('--timeout',type=float,default=8.);main(p.parse_args())
