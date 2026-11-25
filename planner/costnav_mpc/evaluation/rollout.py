"""Closed-loop numerical MPC rollout and full validation trajectory visualizations."""
import argparse
from collections import Counter
from dataclasses import asdict,replace
import json
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from planner.costnav_mpc.configs.defaults import Config,dump
from planner.costnav_mpc.geometry.fields import Scene
from planner.costnav_mpc.models.cost_field import load
from planner.costnav_mpc.control.mpc import CostMPC,State


def arrival_ready(state,goal,status,cfg,arrival_speed=0.,*,final=False):
    if np.linalg.norm(state.position[:2]-goal[:2])>cfg.position_tolerance:
        return False
    if final or arrival_speed==0.:
        return status=='hold'
    return np.linalg.norm(state.velocity)<=arrival_speed and abs(state.yaw_rate)<=1e-6


def draw(scene,model,episode,archive,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    state=archive['position']; time=archive['time']; cmd=archive['command']
    goals=np.asarray(episode['goals'])
    points=np.vstack((state,goals))
    lo=np.maximum(points[:,:2].min(0)-1.,scene.origin)
    hi=np.minimum(points[:,:2].max(0)+1.,scene.origin+(np.array(scene.cost.shape)-1)*.1)
    fig=plt.figure(figsize=(13,8),layout='constrained')
    grid=fig.add_gridspec(2,2,height_ratios=[2,1])
    ax=fig.add_subplot(grid[0,0]); risk=fig.add_subplot(grid[0,1])
    origin=scene.origin
    extent=[origin[0]-.05,origin[0]+scene.cost.shape[0]*.1-.05,
            origin[1]-.05,origin[1]+scene.cost.shape[1]*.1-.05]
    image=ax.imshow(scene.cost.T,origin='lower',extent=extent,cmap='RdYlGn_r',vmin=0,vmax=1)
    ax.plot(state[:,0],state[:,1],color='#0666cc',lw=2,label='executed MPC')
    ax.scatter(goals[:,0],goals[:,1],c='#1d154c',marker='*',s=80,label='GPMP local goals')
    ax.scatter(state[0,0],state[0,1],c='black',marker='s',label='start')
    selected=np.unique(np.linspace(0,len(state)-1,min(16,len(state))).astype(int))
    patches=torch.from_numpy(np.stack([scene.patch(state[i]) for i in selected]))
    with torch.no_grad(): contexts=model.encode(patches)
    probes=torch.zeros(len(selected),1,3,requires_grad=True)
    margins,_=model.query(contexts,probes)
    directions=torch.autograd.grad(margins.sum(),probes)[0][:,0,:2].detach().numpy()
    directions/=np.maximum(np.linalg.norm(directions,axis=1,keepdims=True),1e-3)
    ax.quiver(state[selected,0],state[selected,1],directions[:,0],directions[:,1],
              color='#b128a1',angles='xy',scale_units='xy',scale=4,width=.006,
              label='learned away direction',zorder=4)
    for i,goal in enumerate(goals): ax.annotate(str(i+1),goal[:2],xytext=(4,5),textcoords='offset points')
    for switch in archive['switches']:
        p=state[switch['sample']]
        ax.scatter(*p[:2],facecolors='none',edgecolors='cyan',s=140,lw=2)
    ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),aspect='equal',xlabel='world X (m)',ylabel='world Y (m)')
    ax.legend(fontsize=8,loc='upper right',bbox_to_anchor=(-.12,1.))
    near=archive.get('arrival_speed_tolerance',0.)
    ax.set_title('Full rollout. Cyan rings: '+('near-stop arrivals' if near else 'exact zero-speed stops'))
    fig.colorbar(image,ax=ax,label='GT raw cost')
    center=state[0]
    axis=np.linspace(-1.8,1.8,31)
    x,y=np.meshgrid(axis,axis,indexing='ij')
    q=torch.tensor(np.c_[x.ravel(),y.ravel(),np.zeros(x.size)],dtype=torch.float32)[None]
    q.requires_grad_(True)
    with torch.no_grad(): enc=model.encode(torch.from_numpy(scene.patch(center)[None]))
    d,c=model.query(enc,q)
    gradient=torch.autograd.grad(d.sum(),q)[0][0,:,:2].detach().numpy()
    xy=center[:2]+q.detach().numpy()[0,:,:2]
    risk.scatter(xy[:,0],xy[:,1],c=d.detach().numpy().ravel(),cmap='coolwarm_r',vmin=-1,vmax=1,s=15)
    sub=np.arange(len(xy))[::5]
    direction=gradient[sub]/np.maximum(np.linalg.norm(gradient[sub],axis=1,keepdims=True),1e-3)
    risk.quiver(xy[sub,0],xy[sub,1],direction[:,0],direction[:,1],scale=22,width=.003)
    risk.plot(state[:,0],state[:,1],color='black',lw=1)
    risk.set(xlim=(center[0]-1.9,center[0]+1.9),ylim=(center[1]-1.9,center[1]+1.9),aspect='equal',
             xlabel='world X (m)',ylabel='world Y (m)',title='Learned distance and direction away from high cost')
    velocity=fig.add_subplot(grid[1,:])
    velocity.plot(time,cmd[:,0],label='body vx'); velocity.plot(time,cmd[:,1],label='body vy')
    velocity.plot(time,np.linalg.norm(archive['velocity'],axis=1),label='absolute speed',color='black',alpha=.6)
    for switch in archive['switches']: velocity.axvline(time[switch['sample']],color='teal',alpha=.5)
    velocity.axhline(0,color='gray',lw=.5)
    velocity.set(xlabel='simulation time (s)',ylabel='velocity (m/s)',title='No GPMP path or velocity imitation')
    velocity.legend(ncol=3)
    fig.suptitle(f"{episode['source']} | reached {len(archive['switches'])}/{len(goals)} | {archive['reason']}")
    fig.savefig(path,dpi=140); plt.close(fig)


def run(dataset,checkpoint,output,split='validation',limit=None,arrival_speed=None,position_tolerance=None,
        single_goal=False,route_index=None):
    cfg=Config()
    arrival_speed=cfg.arrival_speed_tolerance if arrival_speed is None else arrival_speed
    if not np.isfinite(arrival_speed) or arrival_speed<0:
        raise ValueError('Arrival speed tolerance must be finite and nonnegative')
    if position_tolerance is not None:
        if not np.isfinite(position_tolerance) or position_tolerance<=0:
            raise ValueError('Position tolerance must be positive and finite')
        cfg=replace(cfg,position_tolerance=position_tolerance)
    torch.set_num_threads(1)
    manifest=json.loads((dataset/'manifest.json').read_text())
    episodes=[e for e in manifest['episodes'] if e['split']==split]
    if route_index is not None:
        if route_index<0 or route_index>=len(episodes): raise ValueError('Route index is outside the selected split')
        episodes=[episodes[route_index]]
    if limit is not None: episodes=episodes[:limit]
    if single_goal:
        episodes=[dict(e,goals=[e['goals'][-1]]) for e in episodes]
    output.mkdir(parents=True,exist_ok=True)
    model,saved=load(checkpoint)
    scene=Scene(Path(manifest['parents'])/f'{split}_map.npz',cfg)
    report=dict(epoch=saved['epoch'],checkpoint=str(checkpoint.resolve()),config=asdict(cfg),
                split=split,mode='numerical integration, fixed Z, no simulator',
                stopping='every local goal requires exact zero speed for 0.5 s',
                expert_matching_loss=False,braking_risk_loss=False,routes=[])
    report['checkpoint_sha256']=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    report['dataset']=str(dataset.resolve())
    report['single_goal']=single_goal
    report['route_index']=route_index
    report['queries']=[dict(source=e['source'],start=e['start'],goals=e['goals']) for e in episodes]
    report['arrival_speed_tolerance']=arrival_speed
    if arrival_speed:
        report['stopping']=f'intermediate goals: speed <= {arrival_speed} m/s for 0.5 s, final goal: exact zero'
    report['dataset_manifest_sha256']=hashlib.sha256((dataset/'manifest.json').read_bytes()).hexdigest()
    report['controller_sha256']=hashlib.sha256(Path(__file__).with_name('mpc.py').read_bytes()).hexdigest()
    for number,episode in enumerate(episodes):
        before=perf_counter(); goals=np.asarray(episode['goals'])
        state=State(np.array(episode['start']),np.zeros(2),np.zeros(2))
        controller=CostMPC(model,scene,cfg=cfg)
        states=[state.position.copy()]; velocities=[state.velocity.copy()]
        accelerations=[state.acceleration.copy()]; commands=[np.zeros(3)]
        times=[0.]; latency=[]; status=[]; switches=[]; yaw=[state.yaw]
        goal_index=0; dwell=0; goal_steps=0; still=0; reason='timeout'
        best_remaining=float('inf'); last_progress=0
        native_prepares=[]; violation=0
        for step in range(int(cfg.goal_timeout/cfg.dt)*len(goals)):
            goal=goals[goal_index]
            field=scene.goal_field(goal,state.position[2])
            if goal_steps==0: native_prepares.append(field.prepare_seconds)
            previous=state
            state,info=controller.solve(state,goal,field)
            if info['remaining']<best_remaining-.02:
                best_remaining=info['remaining']; last_progress=goal_steps
            swept=previous.position[:2]+np.linspace(0,1,10)[:,None]*(state.position[:2]-previous.position[:2])
            unsafe=scene.raw(swept).max()>cfg.raw_limit+1e-7
            violation+=int(unsafe)
            states.append(state.position.copy()); velocities.append(state.velocity.copy())
            accelerations.append(state.acceleration.copy()); commands.append(info['command'])
            times.append((step+1)*cfg.dt); latency.append(info['total_ms']); status.append(info['status']); yaw.append(state.yaw)
            goal_steps+=1
            if goal_steps%50==0:
                print(f"route {number} goal {goal_index+1}: step {goal_steps}, remaining {info['remaining']:.2f}, {info['status']}",flush=True)
            ready=arrival_ready(state,goal,info['status'],cfg,arrival_speed,final=goal_index==len(goals)-1)
            dwell=dwell+1 if ready else 0
            still=still+1 if np.linalg.norm(state.velocity)<.005 and info['status']!='hold' else 0
            if unsafe or info['status']=='braking_infeasible':
                reason='raw_cost_violation' if unsafe else 'infeasible_control'; break
            if dwell>=int(round(cfg.dwell/cfg.dt)):
                switches.append(dict(goal=goal_index,sample=len(states)-1,
                    position_error=float(np.linalg.norm(state.position[:2]-goal[:2])),
                    absolute_speed=float(np.linalg.norm(state.velocity)),yaw_rate=float(state.yaw_rate),
                    criterion='near_stop' if arrival_speed and goal_index<len(goals)-1 else 'exact_stop'))
                goal_index+=1; dwell=0; goal_steps=0; still=0
                best_remaining=float('inf'); last_progress=0
                controller.previous=None
                print(f"route {number}: goal {goal_index}/{len(goals)} stopped at {times[-1]:.1f}s",flush=True)
                if goal_index==len(goals): reason='all_goals_stopped'; break
            if still>=50: reason='stalled'; break
            if goal_steps-last_progress>=80: reason='no_goal_progress'; break
            if goal_steps>=int(cfg.goal_timeout/cfg.dt): reason='goal_timeout'; break
        archive=dict(position=np.asarray(states),velocity=np.asarray(velocities),
            acceleration=np.asarray(accelerations),command=np.asarray(commands),time=np.asarray(times),
            yaw=np.asarray(yaw),latency_ms=np.asarray(latency),switches=switches,reason=reason,
            arrival_speed_tolerance=arrival_speed)
        tag=f'route_{number:02d}'
        np.savez_compressed(output/f'{tag}.npz',**{k:v for k,v in archive.items() if isinstance(v,np.ndarray)},
                            goals=goals,status=np.asarray(status))
        jerk=np.diff(archive['acceleration'],axis=0)/cfg.dt
        row=dict(source=episode['source'],reached=len(switches),goals=len(goals),reason=reason,
            stops=switches,raw_cost_violations=violation,
            max_speed=float(np.linalg.norm(archive['velocity'],axis=1).max()),
            max_acceleration=float(np.linalg.norm(archive['acceleration'],axis=1).max()),
            max_jerk=float(np.linalg.norm(jerk,axis=1).max()),
            solve_ms=dict(p50=float(np.median(latency)),p95=float(np.percentile(latency,95))),
            statuses=dict(Counter(status)),wall_seconds=perf_counter()-before,
            goal_field_prepare_seconds=native_prepares)
        draw(scene,model,episode,archive,output/f'{tag}.png')
        report['routes'].append(row)
        report['complete']=len(report['routes'])==len(episodes)
        report['reached_routes']=sum(r['reason']=='all_goals_stopped' for r in report['routes'])
        dump(output/'report.json',report)
        print(json.dumps(row),flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--split',choices=['train','validation','test'],default='validation')
    p.add_argument('--limit',type=int)
    p.add_argument('--render-only',action='store_true',help='Redraw saved executed states without repeating MPC')
    p.add_argument('--arrival-speed',type=float,default=None,help='Intermediate-goal speed tolerance in m/s, default from Config, 0 preserves exact stopping')
    p.add_argument('--position-tolerance',type=float,default=None,help='Goal XY tolerance in metres, default comes from Config')
    p.add_argument('--single-goal',action='store_true',help='Remove all intermediate goals and use only the original final endpoint')
    p.add_argument('--route-index',type=int,help='Evaluate one route by its index within the selected split')
    a=p.parse_args()
    if a.render_only:
        torch.set_num_threads(1)
        manifest=json.loads((a.dataset/'manifest.json').read_text())
        report=json.loads((a.output/'report.json').read_text())
        if report['checkpoint_sha256']!=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest():
            raise ValueError('Checkpoint differs from the executed rollout')
        scene=Scene(Path(manifest['parents'])/f'{a.split}_map.npz',build_graph=False)
        model,_=load(a.checkpoint)
        for i,row in enumerate(report['routes']):
            episode=next(e for e in manifest['episodes'] if e['source']==row['source'] and e['split']==a.split)
            if report.get('single_goal'): episode=dict(episode,goals=[episode['goals'][-1]])
            with np.load(a.output/f'route_{i:02d}.npz') as data:
                archive={k:data[k] for k in data.files}
            archive.update(switches=row['stops'],reason=row['reason'],
                           arrival_speed_tolerance=report.get('arrival_speed_tolerance',0.))
            draw(scene,model,episode,archive,a.output/f'route_{i:02d}.png')
    else:
        run(a.dataset,a.checkpoint,a.output,a.split,a.limit,a.arrival_speed,a.position_tolerance,
            a.single_goal,a.route_index)


if __name__=='__main__': main()
