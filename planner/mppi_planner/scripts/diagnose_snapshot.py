"""Offline diagnostic only: score a frozen selected control and spatial seeds.
Usage: python -m planner.mppi_planner.scripts.diagnose_snapshot --snapshot <folder>
"""
import argparse,csv,json
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from planner.mppi_planner.plan_manage.resources import FROZEN
from planner.mppi_planner.plan_env.live_scene import LiveScene
from planner.mppi_planner.plan_env.start_access import CostNavStartAccess,online_parameters
from planner.mppi_planner.mppi_opt.online_controller import OnlineCostMPPI
from planner.mppi_planner.mppi_opt.controller import CostMPPI
from planner.mppi_planner.path_searching.guides import SpatialGuides
from planner.mppi_planner.traj_utils.motion_state import State
from planner.mppi_planner.mppi_opt.cost_field import load
from planner.mppi_planner.mppi_opt.config import Config
from common.planning.native_vst import native_log


def main(folder):
    torch.set_num_threads(1)
    snapshot=json.loads((folder/'snapshot.json').read_text());packet=snapshot['packet'];v=snapshot['reconstructed_planning_state']
    state=State(np.array(v['position']),np.array(v['velocity']),np.array(v['acceleration']),v['yaw'],v['yaw_rate'])
    cfg=replace(Config(),raw_limit=packet['cost_limit']);cloud=np.load(folder/'cost.npy')
    with native_log(folder/'diagnostic_native.log'):
        scene=LiveScene(cloud,state.position,cfg);model,_=load(FROZEN/'epoch_30.pt');solver=OnlineCostMPPI(model,scene,cfg=cfg)
        field=scene.goal_field(np.array(packet['local_goal']),state.position[2])
        seeds,desired=CostMPPI.direction_seeds(solver,state,field)
        entry=CostNavStartAccess(online_parameters(packet['cost_limit']))
        nav=np.array(packet['global_reference']['local_target']) if packet.get('global_reference') else np.array(snapshot['context']['goal'])
        access=entry.update(scene,cloud,state.position,nav,packet['cost_version'])
        guides=SpatialGuides()
        if access is None:guides.update(entry.terrain,state,nav,packet['cost_version'])
        routes=guides.select_paths(state,desired)
    with torch.no_grad():encoded=model.encode(torch.from_numpy(scene.patch(state.position)[None]))
    selected=np.array(packet['execution_plan']['controls']);controls=[selected];names=['recorded_selected'];paths=[]
    for i,path in enumerate(routes):
        if path is not None:
            seed=guides.seed(solver,state,path,seeds[i])
            if seed is not None:controls.append(solver.project(state,seed[None])[0]);names.append('spatial_seed_'+str(i));paths.append(path.tolist())
    brake=solver.brake_controls(state)
    if brake is not None:controls.append(brake);names.append('braking')
    controls=np.array(controls);p,velocity,omega,yaw=solver.rollout(state,controls)
    valid,limits,raw,swept=solver.validity(state,controls,(p,velocity,omega,yaw))
    geodesic=field.query(p.reshape(-1,2))[0].reshape(len(p),-1)
    query=np.zeros((1,len(p)*cfg.horizon,3),np.float32);query[0,:,:2]=(p-state.position[:2]).reshape(-1,2)
    with torch.no_grad():distance,cost=model.query(encoded,torch.from_numpy(query))
    distance=distance.numpy().reshape(len(p),-1);cost=cost.numpy().reshape(len(p),-1)
    previous=np.concatenate((np.broadcast_to(state.acceleration,(len(p),1,2)),controls[:,:-1,:2]),axis=1)
    terms=dict(goal_mean=geodesic.mean(1),goal_terminal=2*geodesic[:,-1],learned_cost=2*cost.mean(1),
        distance_barrier=.15*np.minimum(np.logaddexp(0.,(.03-distance)/.05)**2,100.).mean(1),
        raw_cost=10*(np.maximum(raw-cfg.raw_limit,0)**2).mean(1),effort=.03*(controls[:,:,:2]**2).mean((1,2)),
        jerk=.002*(((controls[:,:,:2]-previous)/cfg.dt)**2).mean((1,2)),
        heading=.05*((yaw-desired)**2).mean(1),yaw_rate=.01*(omega**2).mean(1),yaw_accel=.005*(controls[:,:,2]**2).mean(1))
    terminal=packet['planner_goal_kind']=='manual_goal' or packet.get('prefix_exhausted',False)
    if terminal and field.query([state.position[:2]])[0][0]<1.2:
        terms['terminal_speed']=.5*(velocity[:,-1]**2).sum(1);terms['terminal_position']=.2*((p[:,-1]-np.array(packet['local_goal'])[:2])**2).sum(1)
    rows=[]
    for i,name in enumerate(names):
        row=dict(name=name,valid=bool(valid[i]),total=float(sum(values[i] for values in terms.values())),
            length=float(np.linalg.norm(np.diff(np.vstack((state.position[:2],p[i])),axis=0),axis=1).sum()),
            mean_risk=float(cost[i].mean()),min_distance=float(distance[i].min()),raw_max=float(swept[i]),
            end_geodesic=float(geodesic[i,-1]),speed_first=float(np.linalg.norm(velocity[i,0])),
            rejected=[k for k,v in limits.items() if not v[i]],**{k:float(v[i]) for k,v in terms.items()})
        rows.append(row)
    result=dict(recorded_score=packet['selected_score'],recomputed_score=rows[0]['total'],
        score_error=rows[0]['total']-packet['selected_score'],rows=rows,
        original_trajectory_error=float(np.abs(p[0]-np.array(packet['execution_plan']['position'])[1:,:2]).max()),
        start_exemption=packet['start_exemption'],reconstructed_start_access=None if access is None else access.record())
    (folder/'score_diagnosis.json').write_text(json.dumps(result,indent=2))
    with (folder/'score_terms.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    from .plot_timings import configure
    import matplotlib.pyplot as plt
    configure();fig,axes=plt.subplots(1,2,figsize=(14,6),layout='constrained')
    extent=[scene.origin[0],scene.origin[0]+scene.cost.shape[0]*cfg.resolution,scene.origin[1],scene.origin[1]+scene.cost.shape[1]*cfg.resolution]
    axes[0].imshow(scene.cost.T,origin='lower',extent=extent,vmin=0,vmax=1,cmap='RdYlGn_r',alpha=.75)
    for i,name in enumerate(names):
        color='#287fa8' if i==0 else ('#8d5eae' if name=='braking' else '#647784')
        axes[0].plot(p[i,:,0],p[i,:,1],color=color,linewidth=2.5 if i==0 else 1,alpha=1 if i==0 else .6,
            linestyle='-' if valid[i] else '--',label=name if i==0 or name=='braking' else None)
    axes[0].scatter(*state.position[:2],marker='s',color='black');axes[0].scatter(*packet['local_goal'][:2],marker='*',s=120,color='#c22b71')
    axes[0].set(title='暂停快照：选中轨迹与空间引导初值',xlabel='世界 X（m）',ylabel='世界 Y（m）');axes[0].legend();axes[0].set_aspect('equal')
    left=np.zeros(len(rows));colors=['#7a9ab4','#286d94','#d9a143','#b14c5a','#9aaba0','#ab94bb','#b4a19b','#75778d','#8e9c9d','#9a8072']
    for color,(name,values) in zip(colors,terms.items()):axes[1].barh(np.arange(len(rows)),values,left=left,label=name,color=color);left+=values
    axes[1].set_yticks(np.arange(len(rows)),[r['name']+(' ×' if not r['valid'] else '') for r in rows]);axes[1].invert_yaxis();axes[1].set(title='同一评分公式分项（× 为硬约束不通过）',xlabel='代价值');axes[1].legend(fontsize=7,loc='lower right',ncol=2)
    fig.suptitle('离线诊断：不修改在线参数，不恢复仿真',fontsize=16)
    fig.savefig(folder/'diagnosis.png',dpi=170,bbox_inches='tight');plt.close(fig)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--snapshot',type=Path,required=True);a=p.parse_args();main(a.snapshot)
