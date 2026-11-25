"""Inspect fixed-value search reopening and real same-XY physical goals."""
import argparse
import heapq
import json
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import dijkstra
import torch

from planner.costnav_mpc.learning.physical_field.config import Config
from planner.costnav_mpc.learning.layered_risk_value.model import LayeredRiskValue
from planner.costnav_mpc.learning.layered_risk_value.runtime import WindowDataset
from planner.costnav_mpc.learning.layered_risk_value.data import graph_of
from planner.costnav_mpc.learning.layered_risk_value.search import guided, reconstruct
from .height_diagnosis import save, distribution, head


def trace(graph, start, goal, value, budget=2048):
    distance=np.full(graph.shape[0],np.inf);distance[start]=0.
    parent=np.full(graph.shape[0],-1,np.int32)
    queue=[(float(value[start]),0.,int(start))];popped=[];stale=0
    while queue and len(popped)<budget:
        _,cost,node=heapq.heappop(queue)
        if cost>distance[node]+1e-8:
            stale+=1
            continue
        if node==goal:
            path=reconstruct(parent,start,goal)
            return dict(reached=True,cost=cost,expanded=len(popped),unique_expanded=len(set(popped)),
                        repeated_expansions=len(popped)-len(set(popped)),stale_pops=stale),path
        popped.append(node)
        for pos in range(graph.indptr[node],graph.indptr[node+1]):
            target=graph.indices[pos];proposed=cost+float(graph.data[pos])
            if proposed+1e-8<distance[target]:
                distance[target]=proposed;parent[target]=node
                heapq.heappush(queue,(proposed+float(value[target]),proposed,int(target)))
    return dict(reached=False,cost=None,expanded=len(popped),unique_expanded=len(set(popped)),
                repeated_expansions=len(popped)-len(set(popped)),stale_pops=stale),np.array([start])


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--diagnosis',type=Path,required=True)
    args=parser.parse_args()
    manifest=json.loads((args.dataset/'manifest.json').read_text())
    rows={r['id']:r for r in manifest['windows']}
    cases=json.loads((args.diagnosis/'cases.json').read_text())
    groups=json.loads((args.diagnosis/'groups.json').read_text())
    summary=json.loads((args.diagnosis/'summary.json').read_text())
    records=[]
    for c in cases:
        row=rows[c['id']];cpu=WindowDataset(args.dataset,[row])[0];raw={k:v.numpy() for k,v in cpu.items()}
        graph=graph_of(raw);xyz=raw['node_xyz'];start=int(raw['start_node']);goal=int(raw['goal_nodes'][2])
        h=np.load(args.diagnosis/'fields'/f'{c["id"]}.npz')['value']
        truth=raw['node_value'][2];reachable=np.isfinite(truth)
        s,t=raw['valid_edges'];keep=reachable[s]&reachable[t]
        consistency=h[s[keep]]-raw['valid_weight'][keep]-h[t[keep]]
        learned,path=trace(graph,start,goal,h)
        production,info=guided(graph,start,goal,h)
        assert learned['expanded']==info['expanded'] and learned['reached']==info['reached'] and np.array_equal(path,production)
        euclidean=np.linalg.norm(xyz-xyz[goal],axis=1)
        euclid,p=trace(graph,start,goal,euclidean)
        records.append(dict(id=c['id'],group=c['group'],nn=learned,euclidean=euclid,
             reachable_nodes=int(reachable.sum()),gt_cost=float(truth[start]),
             overestimate_fraction=float(np.mean(h[reachable]>truth[reachable]+1e-4)),
             consistency_violation_fraction=float(np.mean(consistency>1e-4)),
             consistency_violation_max=float(np.maximum(consistency,0).max()),
             euclidean_regret=float(euclid['cost']-truth[start]) if euclid['reached'] else None,
             fps_active_fraction=float(np.mean(reachable[raw['token_ids']]))))
    report=dict(cases=len(records),
        learned_search_failures=[r for r in records if not r['nn']['reached']],
        euclidean_reached=sum(r['euclidean']['reached'] for r in records),
        euclidean_expansions=distribution([r['euclidean']['expanded'] for r in records]),
        euclidean_regret=distribution([r['euclidean_regret'] for r in records]),
        nn_repeated_expansions=distribution([r['nn']['repeated_expansions'] for r in records]),
        value_overestimate_fraction=distribution([r['overestimate_fraction'] for r in records]),
        consistency_violation_fraction=distribution([r['consistency_violation_fraction'] for r in records]),
        fps_active_fraction=distribution([r['fps_active_fraction'] for r in records]),records=records)
    save(args.diagnosis/'search_detailed.json',report)
    # Strict same-XY goals are real nodes. Disconnected layers remain disconnected.
    torch.set_num_threads(1)
    saved=torch.load(args.run/'best.pt',map_location='cpu',weights_only=True)
    model=LayeredRiskValue(Config(**saved['config'])).eval();model.load_state_dict(saved['model'])
    selected=[];handled=set()
    for group_name in summary['selected_groups']:
        g=next(g for g in groups if g['name']==group_name)
        row=rows[g['ids'][0]];d=WindowDataset(args.dataset,[row])[0];xyz=d['node_xyz'].numpy()
        graph=graph_of({k:v.numpy() for k,v in d.items()});start=int(d['start_node']);access=dijkstra(graph,indices=start,directed=True)
        columns={}
        for node in np.flatnonzero(d['node_cost'].numpy()<=.3000001):
            columns.setdefault(tuple(np.rint(xyz[node,:2]*10).astype(int)),[]).append(int(node))
        choices=[]
        for nodes in columns.values():
            horizontal=np.linalg.norm(xyz[nodes[0],:2]-xyz[start,:2])
            if not .5<=horizontal<=1.5:continue
            for i,a in enumerate(nodes):
                for b in nodes[i+1:]:
                    if abs(xyz[a,2]-xyz[b,2])>=.5 and (np.isfinite(access[a]) or np.isfinite(access[b])):
                        choices.append((horizontal,a,b))
        if not choices:continue
        _,a,b=min(choices);a,b=sorted((a,b),key=lambda n:xyz[n,2])
        encoded=model.encode_many([d])[0];ids=torch.arange(len(xyz));probes=[]
        for goal in (a,b):
            value,prob=head(model,encoded,ids,d['node_xyz'][goal])
            gt=dijkstra(graph.T.tocsr(),indices=goal,directed=True)
            path,info=guided(graph,start,goal,value)
            probes.append(dict(goal_node=goal,goal_xyz=xyz[goal],gt_reachable=bool(np.isfinite(gt[start])),
                gt_value=float(gt[start]),predicted_value=float(value[start]),predicted_reachable=float(prob[start]),
                search_reached=info['reached'],path_nodes=path.tolist(),path_xyz=xyz[path].tolist()))
            np.savez_compressed(args.diagnosis/'fields'/f'strict_{row["id"]}_{goal}.npz',value=value,reachable=prob,gt_value=gt)
        selected.append(dict(group=group_name,source_id=row['id'],start_xyz=xyz[start],probes=probes))
    save(args.diagnosis/'strict_same_xy_probes.json',dict(scope='Real same-XY physical goals in existing local maps. No fabricated support or connection.',groups=selected))
    print(json.dumps({k:v for k,v in report.items() if k not in ('records','learned_search_failures')},indent=2))


if __name__=='__main__':main()
