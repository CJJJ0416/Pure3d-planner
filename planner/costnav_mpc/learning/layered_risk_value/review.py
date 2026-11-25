"""Fixed held-out visual checks for GT branches and learned value/search."""
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .runtime import WindowDataset,to_device,predictions
from .model import SupportRef
from .data import graph_of
from .search import guided,exact
from scipy.spatial import cKDTree


def render_2d(root,output,records=None,rows=None,trained=False):
    """Route-associated physical layer projection for display only.

    Each XY pixel uses one actual physical node closest in height to the route.
    No heights or map layers are changed in the model or search graph.
    """
    root,output=Path(root),Path(output);output.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((root/'manifest.json').read_text())
    if records is None:
        saved=json.loads((output/'examples.json').read_text());records=saved['examples'];trained=saved['trained_predictions']
    by_id={r['id']:r for r in manifest['windows']};rows=rows or [by_id[r['id']] for r in records]
    data=WindowDataset(root,rows);columns=2;count=len(records);nrows=(count+1)//2
    fig,axes=plt.subplots(nrows,columns,figsize=(12,5*nrows),squeeze=False,layout='constrained')
    for i,(record,row) in enumerate(zip(records,rows)):
        raw={k:v.numpy() for k,v in data[i].items()};xyz=raw['node_xyz'];path=np.array(record['selected_xyz'])
        reference=path if path.ndim==2 and len(path) else raw['start_xyz'][None]
        _,nearest=cKDTree(reference[:,:2]).query(xyz[:,:2]);height_error=abs(xyz[:,2]-reference[nearest,2])
        origin=xyz[:,:2].min(0);ij=np.rint((xyz[:,:2]-origin)/.1).astype(int);shape=ij.max(0)+1
        key=ij[:,0]*shape[1]+ij[:,1];order=np.lexsort((raw['node_cost'],height_error,key));_,first=np.unique(key[order],return_index=True)
        chosen=order[first];chosen=chosen[height_error[chosen]<=.3]
        field=np.full(shape,np.nan,np.float32);field[ij[chosen,0],ij[chosen,1]]=raw['node_cost'][chosen]
        ax=axes.flat[i];cmap=plt.get_cmap('RdYlGn_r').copy();cmap.set_bad('#dce0e3')
        extent=[origin[0]-.05,origin[0]+(shape[0]-.5)*.1,origin[1]-.05,origin[1]+(shape[1]-.5)*.1]
        mark=ax.imshow(field.T,origin='lower',extent=extent,cmap=cmap,vmin=0,vmax=1,interpolation='nearest')
        stage=int(json.loads((output/'examples.json').read_text())['stage']) if (output/'examples.json').exists() else 2
        truth=exact(graph_of(raw),int(raw['start_node']),int(raw['goal_nodes'][stage]))
        if trained and truth is not None:ax.plot(*xyz[truth,:2].T,'--',c='#555',lw=1.5,label='exact graph route')
        if path.ndim==2 and len(path)>1:ax.plot(*path[:,:2].T,c='#1769b0',lw=2.3,label='selected path' if trained else 'GT graph path')
        else:ax.text(.03,.05,'No connected route',transform=ax.transAxes,color='#303d4c',bbox=dict(fc='white',alpha=.85,ec='none'))
        start=raw['start_xyz'];goal=np.array(record['goal_xyz'])
        ax.scatter(*start[:2],c='black',marker='s',s=45,zorder=5,label=f'start Z={start[2]:.2f}')
        ax.scatter(*goal[:2],c='#bd367f',marker='*',s=150,zorder=5,label=f'local goal Z={goal[2]:.2f}')
        ax.set(title=f'{record["kind"]} #{record["id"]} | {record["status"]}',xlabel='world X (m)',ylabel='world Y (m)')
        ax.set_aspect('equal');ax.legend(fontsize=8,loc='best');fig.colorbar(mark,ax=ax,shrink=.75,label='GT trav_cost = cost / 50')
    for ax in axes.flat[count:]:ax.set_visible(False)
    fig.suptitle(('Learned paths' if trained else 'GT data preview')+' | route-associated physical layer | gray: no matching observed layer',fontsize=13)
    fig.savefig(output/'paths_cost_2d.png',dpi=150);plt.close(fig)
    print(str(output/'paths_cost_2d.png'),flush=True)


def examples(rows):
    selected=[]
    for kind in ('flat','detour','up','down'):
        pool=[r for r in rows if r['kind']==kind and r['scenario']=='full']
        if kind=='up':key=lambda r:r['goal_xyz'][2][2]-r['start_xyz'][2]
        elif kind=='down':key=lambda r:r['start_xyz'][2]-r['goal_xyz'][2][2]
        elif kind=='detour':key=lambda r:r['v2']['hard_pairs'][2]
        else:key=lambda r:np.linalg.norm(np.array(r['goal_xyz'][2])-r['start_xyz'])
        row=max(pool,key=key,default=None)
        if row:selected.append(row)
    pairs={}
    for r in rows:
        if r.get('pair_group'):pairs.setdefault(r['pair_group'],[]).append(r)
    pair=max((p for p in pairs.values() if len(p)==2),key=lambda p:abs(p[0]['goal_xyz'][2][2]-p[1]['goal_xyz'][2][2]),default=[]);selected.extend(pair)
    gap=next((r for r in rows if r['scenario']=='approach_gap' and r['kind']=='down'),None)
    if gap is None:gap=next((r for r in rows if r['scenario']=='approach_gap'),None)
    if gap:selected.append(gap)
    return selected


@torch.no_grad()
def render(root,output,rows=None,model=None,stage=2):
    root,output=Path(root),Path(output);output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':9,'axes.titlesize':9,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8})
    manifest=json.loads((root/'manifest.json').read_text())
    rows=rows or [r for r in manifest['windows'] if r['split']=='validation'];rows=examples(rows)
    dataset=WindowDataset(root,rows);device=next(model.parameters()).device if model is not None else 'cpu'
    if model is not None:model.eval()
    fig=plt.figure(figsize=(16,3.8*len(rows)));records=[]
    fig.subplots_adjust(left=.035,right=.97,bottom=.025,top=.965,wspace=.25,hspace=.35)
    for i,row in enumerate(rows):
        cpu=dataset[i];raw={k:v.numpy() for k,v in cpu.items()};xyz=raw['node_xyz'];g=graph_of(raw)
        start,goal=int(raw['start_node']),int(raw['goal_nodes'][stage]);gt=raw['node_value'][stage]
        truth_path=exact(g,start,goal);path=truth_path;estimated=gt.copy();status='GT connected' if path is not None else 'GT disconnected'
        risk_direction=raw['risk_direction'];risk_distance=raw['risk_distance'];branch_value=raw['candidate_value'][stage]
        if model is not None:
            d=to_device(cpu,device);encoded=model.encode_many([d])[0]
            risk,value,_=predictions(model,encoded,d,stage);risk_direction=risk['direction'].cpu().numpy();risk_distance=risk['distance'].cpu().numpy()
            ids=torch.arange(len(xyz),device=device);ref=SupportRef(torch.stack((ids,ids),-1),d['node_cost'].new_zeros(len(ids)))
            field=model.query_value(encoded,d['node_xyz'],ref,d['goal_xyz'][stage]);estimated=torch.expm1(field['log_value']).cpu().numpy()
            branch_value=torch.expm1(value['log_value']).cpu().numpy()
            path,info=guided(g,start,goal,estimated);status=info['status']
            if not info['reached'] and truth_path is not None:path=truth_path;status+=' / exact fallback'
        ax=fig.add_subplot(len(rows),3,3*i+1,projection='3d');ids=np.linspace(0,len(xyz)-1,min(2200,len(xyz)),dtype=int)
        ax.scatter(*xyz[ids].T,c=raw['node_cost'][ids],cmap='RdYlGn_r',vmin=0,vmax=1,s=3,alpha=.3)
        if truth_path is not None:ax.plot(*xyz[truth_path].T,color='#777',lw=1.3,ls='--',label='exact graph route')
        if path is not None:ax.plot(*xyz[path].T,color='#176eb0',lw=2,label='selected route')
        ax.scatter(*raw['start_xyz'],marker='s',c='black',s=30);ax.scatter(*raw['goal_xyz'][stage],marker='*',c='#b53780',s=70)
        ax.set(title=f'{row["kind"]} #{row["id"]}\n{status}',xlabel='X (m)',ylabel='Y (m)',zlabel='body Z (m)');ax.view_init(25,-55)
        ax=fig.add_subplot(len(rows),3,3*i+2)
        group=raw['candidate_group'];first=0
        candidates=np.flatnonzero(group==first);actual=raw['candidate_prefix'][candidates]+raw['candidate_value'][stage,candidates]
        predicted=raw['candidate_prefix'][candidates]+branch_value[candidates]
        x=np.arange(len(candidates));good=np.isfinite(actual)
        ax.bar(x[good]-.17,actual[good],width=.34,label='GT prefix + value',color='#788d9b')
        predicted_finite=np.isfinite(predicted)
        ax.bar(x[predicted_finite]+.17,predicted[predicted_finite],width=.34,label='predicted prefix + value',color='#2683b6')
        for k in x[~good]:ax.text(k,0,'unreachable',rotation=90,fontsize=7)
        ax.set(title='Same decision: legal branch scores',xlabel='branch index',ylabel='passage cost');ax.legend(fontsize=7);ax.grid(alpha=.2)
        ax=fig.add_subplot(len(rows),3,3*i+3,projection='3d');q=raw['risk_xyz']
        ax.scatter(*q.T,c=risk_distance,cmap='coolwarm_r',vmin=-1,vmax=1,s=8)
        chosen=np.flatnonzero(raw['risk_direction_valid'])[::max(1,int(raw['risk_direction_valid'].sum())//18)]
        ax.quiver(*q[chosen].T,*risk_direction[chosen].T,length=.18,normalize=True,color='#36516a')
        ax.set(title='3D risk distance and away direction',xlabel='X',ylabel='Y',zlabel='Z');ax.view_init(25,-55)
        records.append(dict(id=row['id'],kind=row['kind'],status=status,goal_xyz=raw['goal_xyz'][stage].tolist(),
                            selected_xyz=xyz[path].tolist() if path is not None else [],
                            branch_gt=[float(v) if np.isfinite(v) else None for v in actual],branch_prediction=predicted.tolist()))
    fig.suptitle(f'{"Learned" if model is not None else "GT data preview"} branches | local goal {(.75,1.5,3.)[stage]} m | physical XYZ retained',fontsize=15)
    fig.savefig(output/'routes_risk_and_scores.png',dpi=140);plt.close(fig)
    (output/'examples.json').write_text(json.dumps(dict(stage=stage,trained_predictions=model is not None,examples=records),indent=2)+'\n')
    render_2d(root,output,records,rows,model is not None)
    # Separate readable height profiles, rather than mixing numerical velocities
    # into an environment-value training result.
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for record in records:
        p=np.array(record['selected_xyz'])
        if p.ndim!=2 or len(p)<2:continue
        arc=np.r_[0,np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()]
        axes[0].plot(arc,p[:,2],label=f'{record["kind"]} #{record["id"]}')
        if record['kind']=='height_pair':axes[1].plot(arc,p[:,2],label=f'goal Z={record["goal_xyz"][2]:.2f}')
    for ax,title in zip(axes,('Complete local-goal route heights','Same-start different-height targets')):
        ax.set(title=title,xlabel='3D route arc length (m)',ylabel='body reference Z (m)');ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.savefig(output/'height_profiles.png',dpi=150);plt.close(fig)
    print(str(output/'routes_risk_and_scores.png'),flush=True)
