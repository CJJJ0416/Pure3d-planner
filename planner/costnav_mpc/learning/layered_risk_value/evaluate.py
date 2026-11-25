"""Network branch quality separated from bounded-search and exact fallback."""
import json
import time
from pathlib import Path
import numpy as np
import torch
from .runtime import WindowDataset,to_device,predictions
from .model import SupportRef
from .loss import compute
from .data import graph_of
from .search import guided,exact


@torch.no_grad()
def evaluate(model,root,rows,stage,search_budget=2048):
    model.eval();device=next(model.parameters()).device;dataset=WindowDataset(root,rows)
    sync=lambda:torch.cuda.synchronize() if device.type=='cuda' else None
    samples=[];groups={};encode_ms=[];query_ms=[];search_ms=[];pairs=correct=hard_pairs=hard_correct=0;tp=fp=fn=0
    prefix_correct=euclidean_correct=0
    for i,row in enumerate(rows):
        cpu=dataset[i];d=to_device(cpu,device);sync();begin=time.perf_counter();encoded=model.encode_many([d])[0]
        sync();encode_ms.append((time.perf_counter()-begin)*1000);begin=time.perf_counter()
        risk,value,goalvalue=predictions(model,encoded,d,stage);loss,metrics=compute(risk,value,goalvalue,d,stage)
        ids=torch.arange(len(d['node_xyz']),device=device);ref=SupportRef(torch.stack((ids,ids),-1),d['node_cost'].new_zeros(len(ids)))
        field=model.query_value(encoded,d['node_xyz'],ref,d['goal_xyz'][stage])
        sync();query_ms.append((time.perf_counter()-begin)*1000)
        truth=d['candidate_value'][stage];valid=d['candidate_valid'];finite=torch.isfinite(truth)&valid;p=value['reachable']>=.5
        tp+=int((p&finite&valid).sum());fp+=int((p&~finite&valid).sum());fn+=int((~p&finite&valid).sum())
        pairs+=metrics['ranking_pairs'];correct+=metrics['ranking_correct']
        all_pairs=d['branch_pairs'][stage,d['branch_pair_valid'][stage]].long()
        if len(all_pairs):
            a,b=all_pairs.T;actual=d['candidate_prefix']+truth;sign=torch.sign(actual[a]-actual[b])
            prefix_correct+=int((sign*(d['candidate_prefix'][a]-d['candidate_prefix'][b])>0).sum())
            position=d['node_xyz'][d['candidate_nodes'].long()]
            euclidean=d['candidate_prefix']+(position-d['goal_xyz'][stage]).norm(dim=-1)
            euclidean_correct+=int((sign*(euclidean[a]-euclidean[b])>0).sum())
        mask=d['branch_pair_hard'][stage]&d['branch_pair_valid'][stage];pair=d['branch_pairs'][stage,mask].long()
        if len(pair):
            a,b=pair.T;gt=d['candidate_prefix']+truth;pred=d['candidate_prefix']+torch.expm1(value['log_value'])
            hard_pairs+=len(pair);hard_correct+=int(((gt[a]-gt[b])*(pred[a]-pred[b])>0).sum())
        estimated=torch.expm1(field['log_value']).cpu().numpy();raw={k:v.numpy() for k,v in cpu.items()}
        graph=graph_of(raw);start=int(raw['start_node']);goal=int(raw['goal_nodes'][stage]);positive=goal>=0 and np.isfinite(raw['node_value'][stage,start])
        begin=time.perf_counter();path,info=guided(graph,start,goal,estimated,search_budget);fallback=False
        if not info['reached'] and positive:path=exact(graph,start,goal);fallback=True
        search_ms.append((time.perf_counter()-begin)*1000)
        illegal=sum(graph[a,b]<=0 for a,b in zip(path[:-1],path[1:])) if path is not None else 0
        wrong_floor=bool(path is not None and len(path)>1 and path[-1]==goal and abs(raw['node_xyz'][path[-1],2]-raw['goal_xyz'][stage,2])>.075)
        neighbors=raw['start_candidates'];gt=raw['start_candidate_weight']+raw['start_candidate_value'][stage]
        selected=int(np.argmin(raw['start_candidate_weight']+estimated[neighbors])) if len(neighbors) else -1
        best=float(np.min(gt)) if len(gt) else float('inf')
        regret=float(gt[selected]-best) if selected>=0 and np.isfinite(gt[selected]) and np.isfinite(best) else None
        target_set=set(neighbors[np.isfinite(gt)&(gt<=best+.05)].tolist()) if np.isfinite(best) else set()
        chosen=int(neighbors[selected]) if selected>=0 else -1
        dm=d['risk_direction_valid'];angle=torch.rad2deg(torch.acos((risk['direction']*d['risk_direction']).sum(-1).clamp(-1,1)))
        sample=dict(id=row['id'],loss=float(loss),cost_mae=float((risk['cost']-d['risk_cost']).abs().mean()),
                    distance_mae=float((risk['distance']-d['risk_distance']).abs().mean()),
                    log_value_mae=float((value['log_value'][finite]-torch.log1p(truth[finite])).abs().mean()) if bool(finite.any()) else None,
                    value_mae=float((torch.expm1(value['log_value'][finite])-truth[finite]).abs().mean()) if bool(finite.any()) else None,
                    direction_error_deg=float(angle[dm].mean()) if bool(dm.any()) else None,
                    branch_regret=regret,start_branch_correct=chosen in target_set,positive=bool(positive),
                    guided_reached=info['reached'],fallback=fallback,expanded=info['expanded'],
                    final_reached=bool(path is not None and len(path)>0 and goal>=0 and path[-1]==goal),
                    illegal_edges=int(illegal),wrong_floor=int(wrong_floor))
        if row.get('pair_group'):
            groups.setdefault(row['pair_group'],[]).append(dict(correct=chosen in target_set,target=target_set,
                goal=raw['goal_xyz'][stage],positive=bool(positive),start_reachable_probability=float(field['reachable'][start])))
        samples.append(sample)
    eligible=group_correct=0
    for group in groups.values():
        if len(group)!=2 or not all(r['positive'] for r in group):continue
        if abs(group[0]['goal'][2]-group[1]['goal'][2])<=.05 or group[0]['target']&group[1]['target']:continue
        eligible+=1;group_correct+=int(all(r['correct'] for r in group))
    mean=lambda key:float(np.mean([s[key] for s in samples if s[key] is not None])) if any(s[key] is not None for s in samples) else None
    timing=lambda values:dict(p50=float(np.percentile(values,50)),p95=float(np.percentile(values,95)))
    positives=[s for s in samples if s['positive']]
    return dict(loss=mean('loss'),ranking_accuracy=correct/max(pairs,1),ranking_pairs=pairs,
        prefix_only_ranking_accuracy=prefix_correct/max(pairs,1),euclidean_prefix_ranking_accuracy=euclidean_correct/max(pairs,1),
        hard_ranking_accuracy=hard_correct/max(hard_pairs,1),hard_ranking_pairs=hard_pairs,
        height_group_accuracy=group_correct/max(eligible,1),height_groups_evaluated=eligible,
        height_groups_total=len(groups),branch_regret=mean('branch_regret'),log_value_mae=mean('log_value_mae'),value_mae=mean('value_mae'),
        cost_mae=mean('cost_mae'),distance_mae=mean('distance_mae'),direction_error_deg=mean('direction_error_deg'),
        reachable_precision=tp/max(tp+fp,1),reachable_recall=tp/max(tp+fn,1),
        guided_reach_rate=sum(s['guided_reached'] for s in positives)/max(len(positives),1),
        exact_fallback_rate=sum(s['fallback'] for s in positives)/max(len(positives),1),
        final_reach_rate=sum(s['final_reached'] for s in positives)/max(len(positives),1),
        start_branch_accuracy=sum(s['start_branch_correct'] for s in positives)/max(len(positives),1),
        infinite_branch_regret_count=sum(s['branch_regret'] is None for s in positives),
        illegal_edges=sum(s['illegal_edges'] for s in samples),wrong_floor_arrivals=sum(s['wrong_floor'] for s in samples),
        encoding_ms=timing(encode_ms),query_and_metrics_ms=timing(query_ms),search_and_fallback_ms=timing(search_ms),
        samples=len(samples),records=samples)
