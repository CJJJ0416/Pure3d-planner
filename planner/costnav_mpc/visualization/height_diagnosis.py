"""Figures for fixed-checkpoint paired-height diagnosis. No ROS publication."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from planner.costnav_mpc.learning.layered_risk_value.runtime import WindowDataset
from planner.costnav_mpc.learning.layered_risk_value.data import graph_of

COLORS=('#1769aa','#d46a16')


def projected(xyz, route, access):
    _, near=cKDTree(route[:,:2]).query(xyz[:,:2])
    dz=np.abs(xyz[:,2]-route[near,2])
    origin=xyz[:,:2].min(0);ij=np.rint((xyz[:,:2]-origin)/.1).astype(int);shape=ij.max(0)+1
    key=ij[:,0]*shape[1]+ij[:,1]
    allowed=np.flatnonzero(access & (dz<=.3))
    order=allowed[np.lexsort((dz[allowed],key[allowed]))]
    _,first=np.unique(key[order],return_index=True);chosen=order[first]
    extent=[origin[0]-.05,origin[0]+(shape[0]-.5)*.1,origin[1]-.05,origin[1]+(shape[1]-.5)*.1]
    return chosen,ij,shape,extent


def cube(ax,center,size):
    center=np.array(center);size=np.array(size)
    corners=np.array([[i,j,k] for i in (-1,1) for j in (-1,1) for k in (-1,1)])
    xyz=center+corners*size/2
    for i in range(8):
        for j in range(i+1,8):
            if np.count_nonzero(corners[i]!=corners[j])==1:ax.plot(*xyz[[i,j]].T,c='#607b88',lw=.7,alpha=.65)


def context(cases,output):
    fig=plt.figure(figsize=(14,6),layout='constrained')
    xy=fig.add_subplot(1,2,1);spatial=fig.add_subplot(1,2,2,projection='3d')
    start=np.array(cases[0]['start_xyz'])
    for i,c in enumerate(cases):
        with np.load(c['native_route_file']) as r:
            p=r['physical_xyz'];valid=r['valid_samples'];local=p[r['stations']<=3.01]
        color=COLORS[i];final=np.array(c['original_final_goal']);goal=np.array(c['local_goal'])
        xy.plot(*p[:,:2].T,c=color,lw=1,ls='--',alpha=.55,label=f'GPMP context {i}')
        xy.plot(*local[:,:2].T,c=color,lw=3,label=f'3 m local schedule {i}')
        xy.scatter(*goal[:2],c=color,marker='*',s=140,zorder=5)
        xy.annotate(f'local {i}\nZ={goal[2]:.2f}',goal[:2],xytext=(12,24 if i==0 else -34),
                    textcoords='offset points',fontsize=9,color=color,
                    arrowprops=dict(arrowstyle='-',color=color,lw=.7))
        spatial.plot(*p.T,c=color,lw=1.2,ls='--',alpha=.65)
        spatial.plot(*local.T,c=color,lw=3)
        spatial.scatter(*final,c=color,marker='*',s=85)
        spatial.scatter(*goal,c=color,marker='o',s=30)
        spatial.text(*final,f' final {i} Z={final[2]:.2f}',fontsize=8,color=color)
        # Invalid portions are context only, not labels used for the local window.
        if (~valid).any():spatial.scatter(*p[~valid][::3].T,c='#b33b56',s=5,marker='x',alpha=.5)
    a,b=[np.array(c['original_final_goal']) for c in cases]
    xy.scatter(*a[:2],c='#743f7c',marker='D',s=65)
    xy.annotate(f'SAME final XY\nZ={a[2]:.2f} / {b[2]:.2f}',a[:2],xytext=(8,8),textcoords='offset points',fontsize=9)
    spatial.plot(*np.stack((a,b)).T,c='#743f7c',ls=':',lw=2)
    xy.scatter(*start[:2],c='black',marker='s',s=60,label='same start')
    spatial.scatter(*start,c='black',marker='s',s=45)
    xy.add_patch(plt.Rectangle(start[:2]-3.2,6.4,6.4,fill=False,ls=':',color='#607b88',lw=1.2,label='local input XY box'))
    cube(spatial,start,[6.4,6.4,5])
    xy.set(title='Native final goal pair and actual network local goals',xlabel='world X (m)',ylabel='world Y (m)')
    xy.set_aspect('equal');xy.grid(alpha=.18);xy.legend(fontsize=8,loc='best')
    spatial.set(title='Physical body-reference heights retained',xlabel='world X (m)',ylabel='world Y (m)',zlabel='body Z (m)')
    spatial.view_init(26,-54);spatial.set_box_aspect((1,1,.65))
    distance=np.linalg.norm(np.array(cases[0]['local_goal'])[:2]-np.array(cases[1]['local_goal'])[:2])
    fig.suptitle(f'{cases[0]["group"]} | final XY identical, local XY separated by {distance:.2f} m\n'
                 'Dashed: full native GPMP context. Thick: first 3 m used for scheduling. Red crosses: invalid context samples.',fontsize=12)
    fig.savefig(output/'goal_context.png',dpi=160);plt.close(fig)


def values(cases,root,diagnosis,rows,output):
    fig,axes=plt.subplots(2,4,figsize=(21,10),layout='constrained')
    for row_index,c in enumerate(cases):
        d=WindowDataset(root,[rows[c['id']]])[0];raw={k:v.numpy() for k,v in d.items()}
        xyz=raw['node_xyz'];g=graph_of(raw);start=int(raw['start_node']);gt=raw['node_value'][2]
        access=np.isfinite(dijkstra(g,indices=start,directed=True))
        with np.load(diagnosis/'fields'/f'{c["id"]}.npz') as f:pred=f['value']
        gt_path=np.array(c['gt_search']['node_chain'],int);nn_path=np.array(c['nn_search']['node_chain'],int)
        chosen,ij,shape,extent=projected(xyz,xyz[gt_path],access)
        vmax=max(1,float(np.percentile(np.r_[gt[access],pred[access]],98)))
        for k,(field,title) in enumerate(((gt,'GT remaining V'),(pred,'Network remaining V'))):
            grid=np.full(shape,np.nan);grid[ij[chosen,0],ij[chosen,1]]=field[chosen]
            cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#e4e7e9')
            ax=axes[row_index,k]
            mark=ax.imshow(grid.T,origin='lower',extent=extent,cmap=cmap,vmin=0,vmax=vmax,interpolation='nearest')
            ax.plot(*xyz[gt_path,:2].T,c='#e9a2b2',lw=3.4,label='GT exact route')
            if c['nn_search']['reached']:ax.plot(*xyz[nn_path,:2].T,c='#116aae',lw=1.9,label='NN-guided route')
            else:ax.text(.03,.05,'NN search: budget exhausted',transform=ax.transAxes,fontsize=9,bbox=dict(fc='white',ec='none',alpha=.9))
            ax.scatter(*xyz[start,:2],marker='s',c='black',s=35,zorder=5)
            ax.scatter(*np.array(c['local_goal'])[:2],marker='*',c='#dd4087',edgecolors='white',s=130,zorder=5)
            ax.set(title=f'{title} | #{c["id"]}\nlocal goal Z={c["local_goal"][2]:.2f} m',xlabel='world X (m)',ylabel='world Y (m)')
            ax.set_aspect('equal');ax.legend(fontsize=7,loc='best');fig.colorbar(mark,ax=ax,shrink=.68,label='passage value',extend='max')
        ax=axes[row_index,2];q=np.array(c['gt_q']);p=np.array(c['pred_q']);index=np.arange(len(q))
        ax.bar(index-.18,q-q.min(),width=.36,color='#677e8d',label='GT Q - min GT Q')
        ax.bar(index+.18,p-p.min(),width=.36,color='#2582b8',label='NN Q - min NN Q')
        for k,node in enumerate(c['root_neighbors']):
            if node in c['target']:ax.axvspan(k-.45,k+.45,color='#d3e5d7',alpha=.6,zorder=0)
        selected=c['root_neighbors'].index(c['chosen'])
        ax.scatter(selected+.18,.015,c='#b93552',marker='v',s=70,zorder=5,label='NN selected first edge')
        delta=np.array(c['root_xyz'])[:,2]-c['start_xyz'][2]
        ax.set_xticks(index,[f'{i}\n{z:+.2f}' for i,z in enumerate(delta)],fontsize=8)
        ax.set(title=f'First-edge scoring | correct={c["correct"]}\nGT regret={c["chosen_regret"]:.3f}',
               xlabel='neighbor index / delta Z (m)',ylabel='Q relative to its minimum')
        ax.legend(fontsize=7);ax.grid(axis='y',alpha=.2)
        ax.text(.02,.97,f'min GT={q.min():.2f}\nmin NN={p.min():.2f}',transform=ax.transAxes,va='top',fontsize=8)
        ax=axes[row_index,3];points=xyz[gt_path];arc=np.r_[0,np.linalg.norm(np.diff(points,axis=0),axis=1).cumsum()]
        ax.plot(arc,gt[gt_path],color='#677e8d',lw=2,label='GT V on GT route')
        ax.plot(arc,pred[gt_path],color='#2582b8',lw=2,label='NN V on GT route')
        ax.set(title='Value decreases along an executable route',xlabel='3D route arc length (m)',ylabel='remaining value')
        ax.grid(alpha=.2);ax.legend(fontsize=7,loc='upper right')
        height=ax.twinx();height.plot(arc,points[:,2],ls=':',c='#bd7537',lw=1.4)
        height.set_ylabel('GT-route body Z (m)',color='#9f642c',fontsize=8);height.tick_params(axis='y',colors='#9f642c',labelsize=8)
    fig.suptitle(f'{cases[0]["group"]} | fixed epoch 27 | Q = first-edge cost + remaining value\n'
        'Both fields use the same route-associated physical layer. Gray is outside the start component. Green score bands: GT acceptable edges.',fontsize=12)
    fig.savefig(output/'values_routes_scores.png',dpi=160);plt.close(fig)


def overview(summary,search,out):
    fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
    r=summary['original_height_group']['regions'];names=list(r);vals=[r[n]['correct']/r[n]['groups'] for n in names]
    bars=axes[0,0].bar(['held-out straight stairs','held-out ramp'],vals,color=['#367eab','#d27448'])
    for b,n in zip(bars,names):axes[0,0].text(b.get_x()+b.get_width()/2,b.get_height()+.025,f'{r[n]["correct"]}/{r[n]["groups"]}',ha='center')
    axes[0,0].set(title='Paired local-goal first-edge score',ylabel='both cases correct',ylim=(0,1.05))
    probes=summary['feature_mask_group_accuracy'];v=[summary['original_height_group']['accuracy'],probes['goal_z_zero'],probes['all_z_zero'],probes['goal_xy_zero']]
    bars=axes[0,1].bar(['normal','goal Z masked','all Z masked','goal XY masked'],v,color=['#367eab','#6ea5b6','#9cae9e','#b47769'])
    for b,value in zip(bars,v):axes[0,1].text(b.get_x()+b.get_width()/2,value+.025,f'{100*value:.1f}%',ha='center')
    axes[0,1].set(title='Fixed-checkpoint feature probes (no retraining)',ylabel='paired first-edge accuracy',ylim=(0,1.05));axes[0,1].tick_params(axis='x',labelsize=8)
    values=summary['score_sensitivity_xyz_per_m'];axes[1,0].bar(['goal X','goal Y','goal Z'],values,color=['#337da3','#62a4a5','#b77e55'])
    axes[1,0].set(title='Relative first-edge score sensitivity',ylabel='centered score derivative norm per meter')
    names=['exact GT value','NN value','Euclidean A*','zero value'];exp=[summary['search']['gt_search']['expansions']['p50'],summary['search']['nn_search']['expansions']['p50'],search['euclidean_expansions']['p50'],summary['search']['zero_search']['expansions']['p50']]
    bars=axes[1,1].bar(names,exp,color=['#6d927f','#337da3','#9a8f57','#84919b'])
    for b,value in zip(bars,exp):axes[1,1].text(b.get_x()+b.get_width()/2,value+10,f'{value:.0f}',ha='center')
    axes[1,1].set(title='Same graph: search expansions P50',ylabel='node expansion events');axes[1,1].tick_params(axis='x',labelsize=8)
    for ax in axes.flat:ax.grid(axis='y',alpha=.17)
    fig.suptitle('Diagnosis of 54.8% | 160 original same-XY final-goal groups → zero same-XY local-goal pairs\n'
                 'Feature masking is an OOD sensitivity probe, not a trained ablation. Search does not define the 54.8% metric.',fontsize=12)
    fig.savefig(out/'diagnosis_overview.png',dpi=170);plt.close(fig)


def strict_probe(group,root,rows,out):
    row=rows[group['source_id']];d=WindowDataset(root,[row])[0];xyz=d['node_xyz'].numpy();start=np.array(group['start_xyz'])
    fig=plt.figure(figsize=(12,5.7),layout='constrained');ax=fig.add_subplot(1,2,1,projection='3d')
    choose=np.linspace(0,len(xyz)-1,min(len(xyz),2600),dtype=int)
    ax.scatter(*xyz[choose].T,c=d['node_cost'].numpy()[choose],cmap='RdYlGn_r',s=3,alpha=.25,vmin=0,vmax=1)
    for i,p in enumerate(group['probes']):
        goal=np.array(p['goal_xyz']);ax.scatter(*goal,c=COLORS[i],marker='*',s=100)
        ax.text(*goal,f' G{i} Z={goal[2]:.2f}',fontsize=9,color=COLORS[i])
        if p['search_reached']:
            path=np.array(p['path_xyz']);ax.plot(*path.T,c=COLORS[i],lw=2.5)
    ends=np.array([p['goal_xyz'] for p in group['probes']]);ax.plot(*ends.T,c='#754b81',ls=':',lw=2)
    ax.scatter(*start,c='black',marker='s',s=45)
    ax.set(title='Real same-XY nodes in this local snapshot',xlabel='X (m)',ylabel='Y (m)',zlabel='body Z (m)');ax.view_init(24,-54)
    ax=fig.add_subplot(1,2,2)
    gt=[float(p['gt_reachable']) for p in group['probes']];pred=[p['predicted_reachable'] for p in group['probes']];x=np.arange(2)
    ax.bar(x-.17,gt,.34,color='#748b83',label='GT local reachability')
    ax.bar(x+.17,pred,.34,color='#337fa9',label='network probability')
    for i,p in enumerate(group['probes']):
        true='infinity' if p['gt_value'] is None else f'{p["gt_value"]:.2f}'
        ax.text(i,.98,f'GT V={true}\nNN V={p["predicted_value"]:.2f}',ha='center',va='top',fontsize=9)
    ax.set(xticks=x,xticklabels=[f'G{i}, Z={p["goal_xyz"][2]:.2f}' for i,p in enumerate(group['probes'])],ylabel='reachability',ylim=(0,1.27))
    ax.legend(loc='upper right',fontsize=8);ax.grid(axis='y',alpha=.2)
    fig.suptitle(f'{group["group"]} | strict same-XY control\n'
                'One layer is disconnected inside the 6.4 m window. It is not a dual-reachable floor-choice test.',fontsize=12)
    fig.savefig(out/'strict_same_xy.png',dpi=170);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--diagnosis',type=Path,required=True)
    args=parser.parse_args();out=args.diagnosis
    plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8})
    manifest=json.loads((args.dataset/'manifest.json').read_text());rows={r['id']:r for r in manifest['windows']}
    cases=json.loads((out/'cases.json').read_text());summary=json.loads((out/'summary.json').read_text());search=json.loads((out/'search_detailed.json').read_text())
    for name in summary['selected_groups']:
        folder=out/name;folder.mkdir(exist_ok=True);pair=[c for c in cases if c['group']==name]
        context(pair,folder);values(pair,args.dataset,out,rows,folder)
    strict=json.loads((out/'strict_same_xy_probes.json').read_text())
    for g in strict['groups']:
        strict_probe(g,args.dataset,rows,out/g['group'])
    overview(summary,search,out)
    print(json.dumps(dict(output=str(out.resolve()),groups=summary['selected_groups'])))


if __name__=='__main__':main()
