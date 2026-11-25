"""GT held-out evaluation. Graph legality and learned success are reported separately."""
import json
import time
from pathlib import Path
import numpy as np
import torch
from scipy.sparse import csr_matrix
from .model import SupportRef


def tensors(path,device):
    with np.load(path) as d:
        return {k:torch.as_tensor(d[k],device=device) for k in d.files
                if k in ('node_xyz','node_cost','edge_index','edge_valid','start_xyz','query_xyz','query_refs','query_fraction',
                         'target_cost','target_distance','target_direction','direction_valid','target_value','target_approach','goal_xyz')}


def predict(model,d,stage):
    encoded=model.encode(d['node_xyz'],d['node_cost'],d['edge_index'].long(),d['edge_valid'],d['start_xyz'])
    refs=SupportRef(d['query_refs'].long(),d['query_fraction'])
    risk=model.query_risk(encoded,d['query_xyz'],refs)
    value=model.query_value(encoded,d['query_xyz'],refs,d['goal_xyz'][stage])
    target=dict(cost=d['target_cost'],distance=d['target_distance'],direction=d['target_direction'],
                direction_valid=d['direction_valid'],value=d['target_value'][stage],approach=d['target_approach'])
    return encoded,risk,value,target


def decode(d,estimated,stage):
    xyz=d['node_xyz'];source=int(d['start_node']);goal=int(d['goal_nodes'][stage]);n=len(xyz)
    s,t=d['valid_edges'];g=csr_matrix((d['valid_weight'],(s,t)),shape=(n,n))
    route=[source];visited={source}
    # Hard connectivity is already part of the runtime graph, not a learned label bypass.
    from scipy.sparse.csgraph import breadth_first_order
    connected=set(breadth_first_order(g,source,directed=True,return_predecessors=False).tolist())
    if goal<0 or goal not in connected:return route,'graph_disconnected'
    for _ in range(64):
        at=route[-1]
        if at==goal:return route,'goal_reached'
        begin,end=g.indptr[at:at+2];choices=g.indices[begin:end];weights=g.data[begin:end]
        keep=np.array([int(i) not in visited for i in choices]);choices,weights=choices[keep],weights[keep]
        if not len(choices):return route,'no_unvisited_neighbor'
        next_node=int(choices[np.argmin(weights+estimated[choices])]);visited.add(next_node);route.append(next_node)
    return route,'step_limit'


@torch.no_grad()
def evaluate(model,dataset,rows,stage):
    device=next(model.parameters()).device;model.eval();samples=[];groups={};encode_times=[];query_times=[];batch_times=[];illegal=0;wrong_floor=0
    from .loss import compute
    sync=lambda:torch.cuda.synchronize() if device.type=='cuda' else None
    for row in rows:
        d=tensors(dataset/row['file'],device);sync();begin=time.perf_counter()
        encoded=model.encode(d['node_xyz'],d['node_cost'],d['edge_index'].long(),d['edge_valid'],d['start_xyz'])
        sync();encode_times.append((time.perf_counter()-begin)*1000)
        refs=SupportRef(d['query_refs'].long(),d['query_fraction']);sync();begin=time.perf_counter()
        risk=model.query_risk(encoded,d['query_xyz'],refs);value=model.query_value(encoded,d['query_xyz'],refs,d['goal_xyz'][stage])
        sync();batch_times.append((time.perf_counter()-begin)*1000)
        target=dict(cost=d['target_cost'],distance=d['target_distance'],direction=d['target_direction'],
                    direction_valid=d['direction_valid'],value=d['target_value'][stage],approach=d['target_approach'])
        loss,metrics=compute(risk,value,target)
        finite=torch.isfinite(target['value']);prediction=value['reachable']>=.5
        valid_direction=target['direction_valid'];cosine=(risk['direction']*target['direction']).sum(-1).clamp(-1,1)
        angle=torch.rad2deg(torch.acos(cosine[valid_direction]))
        sample=dict(loss=float(loss),cost_mae=float((risk['cost']-target['cost']).abs().mean()),
                    distance_mae=float((risk['distance']-target['distance']).abs().mean()),
                    direction_error_deg=float(angle.mean()) if len(angle) else float('nan'),
                    ranking_accuracy=metrics['ranking_accuracy'],tp=int((prediction&finite).sum()),
                    fp=int((prediction&~finite).sum()),fn=int((~prediction&finite).sum()))
        ids=torch.arange(len(d['node_xyz']),device=device);refs=SupportRef(torch.stack((ids,ids),-1),torch.zeros(len(ids),device=device))
        sync();begin=time.perf_counter();field=model.query_value(encoded,d['node_xyz'],refs,d['goal_xyz'][stage]);sync()
        query_times.append((time.perf_counter()-begin)*1000)
        estimated=torch.expm1(field['log_value']).cpu().numpy()
        with np.load(dataset/row['file']) as raw:
            path,status=decode(raw,estimated,stage);xyz=raw['node_xyz'];goal=int(raw['goal_nodes'][stage])
            start_node=int(raw['start_node']);positive=bool(goal>=0 and np.isfinite(raw['node_value'][stage,start_node]))
            sample.update(reached=status=='goal_reached',positive=positive,status=status)
            edges=set(map(tuple,raw['valid_edges'].T.tolist()))
            illegal+=sum((a,b) not in edges for a,b in zip(path[:-1],path[1:]))
            if status=='goal_reached' and abs(xyz[path[-1],2]-raw['goal_xyz'][stage,2])>.075:wrong_floor+=1
        if row.get('pair_group'):
            correct=(sample['reached'] if positive else status=='graph_disconnected' and float(field['reachable'][start_node])<.5)
            groups.setdefault(row['pair_group'],[]).append(correct)
        samples.append(sample)
    finite_mean=lambda key:float(np.mean([r[key] for r in samples if np.isfinite(r[key])])) if any(np.isfinite(r[key]) for r in samples) else 0.
    tp,fp,fn=(sum(r[k] for r in samples) for k in ('tp','fp','fn'))
    positives=[r for r in samples if r['positive']]
    return dict(loss=finite_mean('loss'),cost_mae=finite_mean('cost_mae'),distance_mae=finite_mean('distance_mae'),direction_error_deg=finite_mean('direction_error_deg'),
                ranking_accuracy=finite_mean('ranking_accuracy'),reachable_precision=tp/max(tp+fp,1),reachable_recall=tp/max(tp+fn,1),
                positive_goal_reach_rate=sum(r['reached'] for r in positives)/max(len(positives),1),
                height_group_accuracy=sum(all(v) and len(v)==2 for v in groups.values())/max(len(groups),1),
                illegal_edges=illegal,wrong_floor_arrivals=wrong_floor,
                encoding_ms=dict(p50=float(np.percentile(encode_times,50)),p95=float(np.percentile(encode_times,95))),
                batch_256_query_ms=dict(p50=float(np.percentile(batch_times,50)),p95=float(np.percentile(batch_times,95))),
                node_value_query_ms=dict(p50=float(np.percentile(query_times,50)),p95=float(np.percentile(query_times,95))),samples=len(samples))
