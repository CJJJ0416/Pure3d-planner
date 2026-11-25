"""Reuse the old MPPI spatial-group front end with a frozen 3D value field.

This compares route-prefix ranking, not the 512-sample dynamic MPPI controller.
The old Light Z/XYZ/cost candidate priors remain visible and are not credited
to the learned value model. No optimizer, training or ROS publisher is used.
"""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

from planner.costnav_mpc.geometry.candidates import CandidateOptions
from planner.costnav_mpc.geometry.spatial_candidates import query
from planner.costnav_mpc.geometry.route_diversity import RouteDiversity
from planner.costnav_mpc.learning.layered_risk_value.runtime import WindowDataset
from planner.costnav_mpc.learning.layered_risk_value.data import graph_of
from .height_diagnosis import save,distribution


def candidates(raw,goal):
    g=graph_of(raw);start=int(raw['start_node']);xyz=raw['node_xyz']
    search=SimpleNamespace(graph=g,xyz=xyz,cost=raw['node_cost'],up=np.array([0.,0.,1.]),astar_cost_weight=4.,cost_limit=.3)
    began=perf_counter();result=query(search,start,goal,CandidateOptions(max_candidates=32,direction_sectors=16))
    rows=result['candidates'];guide=RouteDiversity();guide.paths=[xyz[r['node_path']] for r in rows]
    selected=guide.select_paths(SimpleNamespace(position=xyz[start]),0.)
    indices=[]
    for path in selected:
        if path is None:continue
        indices.append(next(i for i,p in enumerate(guide.paths) if np.array_equal(p,path)))
    return g,[rows[i] for i in indices],result,1000*(perf_counter()-began)


def attribution(records,cases,eligible):
    by_id={r['id']:r for r in records};by_case={c['id']:c for c in cases}
    return dict(nn_prefix_regret_le_0_05=sum(r['completion_regret']<=.050001 for r in records)/len(records),
        oracle_prefix_regret_le_0_05=sum(r['candidate_oracle_regret']<=.050001 for r in records)/len(records),
        nn_group_both_prefix_near_optimal=sum(all(by_id[i]['completion_regret']<=.050001 for i in g['ids']) for g in eligible)/len(eligible),
        light_first_paired_first_accuracy=sum(all(by_id[i]['paths'][0][1] in by_case[i]['target'] for i in g['ids']) for g in eligible)/len(eligible),
        light_first_completion_regret_p50_p95=np.percentile([r['gt_q'][0]-by_case[r['id']]['gt_optimal_value'] for r in records],[50,95]).tolist(),
        nn_beats_light_first_gt_q=sum(r['gt_q'][r['nn_choice']]<r['gt_q'][0]-.0001 for r in records),
        nn_loses_to_light_first_gt_q=sum(r['gt_q'][r['nn_choice']]>r['gt_q'][0]+.0001 for r in records))


def plot_pair(pair,cases,root,manifest_rows,out):
    fig,axes=plt.subplots(2,3,figsize=(16,10),layout='constrained')
    for row,record in enumerate(pair):
        case=cases[record['id']];data=WindowDataset(root,[manifest_rows[record['id']]])[0]
        raw={k:v.numpy() for k,v in data.items()};xyz=raw['node_xyz'];start=int(raw['start_node']);goal=np.array(case['local_goal'])
        reference=np.array(case['gt_search']['xyz']);_,near=cKDTree(reference[:,:2]).query(xyz[:,:2]);dz=abs(xyz[:,2]-reference[near,2])
        origin=xyz[:,:2].min(0);ij=np.rint((xyz[:,:2]-origin)/.1).astype(int);shape=ij.max(0)+1;key=ij[:,0]*shape[1]+ij[:,1]
        order=np.lexsort((raw['node_cost'],dz,key));_,first=np.unique(key[order],return_index=True);chosen=order[first];chosen=chosen[dz[chosen]<=.3]
        field=np.full(shape,np.nan);field[ij[chosen,0],ij[chosen,1]]=raw['node_cost'][chosen]
        cmap=plt.get_cmap('RdYlGn_r').copy();cmap.set_bad('#e5e8ea')
        extent=[origin[0]-.05,origin[0]+(shape[0]-.5)*.1,origin[1]-.05,origin[1]+(shape[1]-.5)*.1]
        ax=axes[row,0];ax.imshow(field.T,extent=extent,origin='lower',cmap=cmap,vmin=0,vmax=1)
        colors=plt.get_cmap('tab10')(np.arange(len(record['paths'])))
        for k,chain in enumerate(record['paths']):
            p=xyz[chain];ax.plot(*p[:,:2].T,color=colors[k],lw=1.1,alpha=.8);ax.text(*p[-1,:2],str(k),fontsize=8,color=colors[k])
        p=xyz[record['paths'][record['nn_choice']]];ax.plot(*p[:,:2].T,c='#0065b2',lw=3,label='NN-selected prefix')
        p=xyz[record['paths'][record['oracle_choice']]];ax.plot(*p[:,:2].T,c='#172d20',lw=2,ls='--',label='GT-best among these prefixes')
        ax.scatter(*xyz[start,:2],c='black',marker='s',s=40);ax.scatter(*goal[:2],c='#bd3f7d',marker='*',s=100)
        ax.set(title=f'#{record["id"]}: {record["groups"]} diverse 3D prefixes',xlabel='world X (m)',ylabel='world Y (m)');ax.set_aspect('equal');ax.legend(fontsize=7)
        gt=np.array(record['gt_q']);nn=np.array(record['nn_q']);x=np.arange(len(gt));ax=axes[row,1]
        ax.bar(x-.18,gt-gt.min(),.36,color='#708b83',label='GT Q - minimum')
        ax.bar(x+.18,nn-nn.min(),.36,color='#3483ae',label='NN Q - minimum')
        ax.scatter(record['nn_choice']+.18,.015,c='#b23d5b',marker='v',s=65,zorder=4)
        ax.set(title=f'Full-prefix score: actual prefix cost + terminal V\nfirst edge: old={case["correct"]}, grouped={record["first_correct"]}',xlabel='route group',ylabel='relative passage score',xticks=x)
        ax.legend(fontsize=7);ax.grid(axis='y',alpha=.2)
        ax=axes[row,2]
        for k,chain in enumerate(record['paths']):
            p=xyz[chain];s=np.r_[0,np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()]
            ax.plot(s,p[:,2],color=colors[k],alpha=.7,lw=1.1)
        p=xyz[record['paths'][record['nn_choice']]];s=np.r_[0,np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()];ax.plot(s,p[:,2],c='#0065b2',lw=3,label='NN-selected prefix')
        ax.axhline(goal[2],c='#b43a7f',ls=':',label='local goal Z')
        ax.set(title=f'Support height retained | GT regret={record["completion_regret"]:.3f}',xlabel='3D prefix arc length (m)',ylabel='body Z (m)');ax.legend(fontsize=7);ax.grid(alpha=.2)
    fig.suptitle(f'{pair[0]["group"]} | old MPPI spatial-group idea + frozen layered value\n'
        'Diagnostic route ranking only. Light candidate priors retained. No control sampling, MPC rollout, training or online change.',fontsize=12)
    fig.savefig(out/f'{pair[0]["group"]}.png',dpi=160);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--diagnosis',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();root=args.dataset.resolve();diagnosis=args.diagnosis.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    summary=json.loads((diagnosis/'summary.json').read_text());manifest=json.loads((root/'manifest.json').read_text());rows={r['id']:r for r in manifest['windows']}
    assert hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest()==summary['dataset_sha256']
    cases=json.loads((diagnosis/'cases.json').read_text());records=[]
    for case in cases:
        row=rows[case['id']];data=WindowDataset(root,[row])[0];raw={k:v.numpy() for k,v in data.items()}
        g,paths,tree,elapsed=candidates(raw,np.array(case['local_goal']))
        if not paths:raise ValueError(f'No prefix for {case["id"]}')
        with np.load(diagnosis/'fields'/f'{case["id"]}.npz') as f:pred=f['value']
        ends=np.array([p['node_id'] for p in paths]);cost=tree['distances'][ends]
        gt_q=cost+raw['node_value'][2,ends];nn_q=cost+pred[ends]
        oracle=int(np.argmin(gt_q));selected=int(np.argmin(nn_q));chain=paths[selected]['node_path']
        for p in paths:
            assert all(g[a,b]>0 for a,b in zip(p['node_path'][:-1],p['node_path'][1:]))
        first=[int(p['node_path'][1]) for p in paths]
        records.append(dict(id=case['id'],group=case['group'],groups=len(paths),pool=len(tree['candidates']),
            unique_first_edges=len(set(first)),query_ms=elapsed,old_first_correct=case['correct'],
            first_correct=first[selected] in case['target'],oracle_first_correct=first[oracle] in case['target'],
            root_coverage=any(n in case['target'] for n in first),nn_choice=selected,oracle_choice=oracle,
            completion_regret=float(gt_q[selected]-case['gt_optimal_value']),
            candidate_oracle_regret=float(gt_q[oracle]-case['gt_optimal_value']),
            nn_vs_pool_oracle_regret=float(gt_q[selected]-gt_q[oracle]),
            paths=[p['node_path'].tolist() for p in paths],gt_q=gt_q.tolist(),nn_q=nn_q.tolist()))
    by_id={r['id']:r for r in records};groups=json.loads((diagnosis/'groups.json').read_text());eligible=[g for g in groups if g['eligible']]
    paired=lambda key:sum(all(by_id[i][key] for i in g['ids']) for g in eligible)/len(eligible)
    report=dict(scope='Frozen cached values + old spatial front-end + <=8 diverse routes. Not a full MPPI controller test.',
        manual_candidate_priors=dict(z_weight=8.,xyz_weight=2.,cost_weight=1.,direction_sectors=16,radial_bands=2),
        current_edge_weight='length_3d * (1 + 4 * mean_cost)',horizon_m=3.,
        checkpoint_sha256=summary['checkpoint_sha256'],dataset_sha256=summary['dataset_sha256'],
        eligible_groups=len(eligible),old_paired_first_accuracy=paired('old_first_correct'),
        grouped_paired_first_accuracy=paired('first_correct'),oracle_paired_first_accuracy=paired('oracle_first_correct'),
        paired_candidate_coverage=paired('root_coverage'),
        completion_regret=distribution([r['completion_regret'] for r in records]),
        pool_oracle_regret=distribution([r['candidate_oracle_regret'] for r in records]),
        selection_vs_pool_regret=distribution([r['nn_vs_pool_oracle_regret'] for r in records]),
        groups_per_case=distribution([r['groups'] for r in records]),query_ms=distribution([r['query_ms'] for r in records]),
        unique_first_edges=distribution([r['unique_first_edges'] for r in records]),training_started=False,production_changed=False)
    save(out/'records.json',records);save(out/'summary.json',report)
    save(out/'attribution.json',attribution(records,cases,eligible))
    case_by_id={c['id']:c for c in cases}
    worst=max(records,key=lambda r:r['completion_regret'])['group']
    for name in dict.fromkeys(summary['selected_groups']+[worst]):plot_pair([r for r in records if r['group']==name],case_by_id,root,rows,out)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
