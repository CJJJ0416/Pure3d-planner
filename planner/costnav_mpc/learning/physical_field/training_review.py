"""Every-three-epoch validation plots. Synthetic motion is labeled explicitly."""
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from .evaluate import tensors,predict,decode
from .model import SupportRef
from planner.costnav_mpc.visualization.plot_style import configure


def motion(path,dt=.1,speed=.8,acceleration=.6):
    if len(path)<2:return np.array([0.]),np.zeros((1,2))
    arc=np.r_[0.,np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1).cumsum()]
    keep=np.r_[True,np.diff(arc)>1e-7];arc,path=arc[keep],path[keep]
    position=0.;v=0.;a=0.;result=[];times=[]
    for step in range(1000):
        remaining=arc[-1]-position;target=min(speed,np.sqrt(max(0.,2*acceleration*remaining)))
        a+=np.clip((target-v)/dt-a,-3*dt,3*dt);a=np.clip(a,-acceleration,acceleration)
        v=np.clip(v+a*dt,0,speed);position=min(arc[-1],position+v*dt)
        segment=min(max(np.searchsorted(arc,position)-1,0),len(arc)-2)
        tangent=path[segment+1,:2]-path[segment,:2];tangent/=max(np.linalg.norm(tangent),1e-8)
        # yaw=0 is the declared virtual frame. Z remains the graph height metadata.
        result.append(v*tangent);times.append(step*dt)
        if remaining<.02 and v<.03:break
    return np.array(times),np.array(result)


@torch.no_grad()
def render(model,root,rows,stage,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);configure();device=next(model.parameters()).device;model.eval()
    examples=[]
    for kind in ('up','down','height_pair','detour'):
        row=next((r for r in rows if r['kind']==kind and r['scenario']=='full'),None)
        if row:examples.append(row)
    fig=plt.figure(figsize=(16,4*len(examples)),layout='constrained')
    for k,row in enumerate(examples):
        d=tensors(root/row['file'],device);encoded,risk,value,target=predict(model,d,stage)
        n=len(d['node_xyz']);ids=torch.arange(n,device=device);ref=SupportRef(torch.stack((ids,ids),-1),torch.zeros(n,device=device))
        v=model.query_value(encoded,d['node_xyz'],ref,d['goal_xyz'][stage]);estimated=torch.expm1(v['log_value']).cpu().numpy()
        with np.load(root/row['file']) as raw:
            indices,status=decode(raw,estimated,stage);xyz=raw['node_xyz'];path=xyz[indices]
            ax=fig.add_subplot(len(examples),3,3*k+1,projection='3d');sample=np.arange(0,n,max(1,n//2500))
            ax.scatter(*xyz[sample].T,c=raw['node_cost'][sample],cmap='RdYlGn_r',vmin=0,vmax=1,s=3,alpha=.45)
            ax.plot(*path.T,color='#176fab',lw=2);ax.scatter(*raw['goal_xyz'][stage],marker='*',c='#b74382',s=90)
            ax.set(title=f'{row["kind"]}: {status}',xlabel='X',ylabel='Y',zlabel='body Z');ax.view_init(25,-55)
            ax=fig.add_subplot(len(examples),3,3*k+2,projection='3d');q=raw['query_xyz'];directions=risk['direction'].cpu().numpy();chosen=np.flatnonzero(raw['direction_valid'])[::10]
            ax.scatter(*q.T,c=risk['distance'].cpu().numpy(),cmap='coolwarm_r',vmin=-1,vmax=1,s=6)
            ax.quiver(*q[chosen].T,*directions[chosen].T,length=.2,normalize=True,color='#344c66');ax.set(title='Learned risk distance and 3D direction',xlabel='X',ylabel='Y',zlabel='Z')
            ax=fig.add_subplot(len(examples),3,3*k+3);t,vel=motion(path)
            ax.plot(t,vel[:,0],label='virtual vx');ax.plot(t,vel[:,1],label='virtual vy');ax.set(title='Graph-path numerical replay, yaw=0\nNot learned velocity / not Gazebo',xlabel='time (s)',ylabel='m/s');ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.suptitle(f'Validation only | curriculum goal {(.75,1.5,3.)[stage]} m | no GPMP imitation loss',fontsize=15)
    fig.savefig(output/'validation.png',dpi=160);plt.close(fig)
