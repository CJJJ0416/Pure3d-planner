"""Risk samples and explicit same-decision legal branches derived from GT."""
from collections import Counter
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from planner.costnav_mpc.learning.physical_field.config import Config,dump
from planner.costnav_mpc.learning.physical_field.prepare import sha
from . import DATA_TYPE

RISK_QUERIES=128
CANDIDATES=128
PAIRS=512


def fps(xyz,anchor,cfg=Config()):
    points=(xyz-anchor)/np.array([cfg.width/2,cfg.width/2,cfg.height/2],np.float32)
    distance=np.full(len(points),np.inf,np.float32);ids=[]
    at=int(np.square(points).sum(1).argmin())
    for _ in range(min(cfg.tokens,len(points))):
        ids.append(at);distance=np.minimum(distance,np.square(points-points[at]).sum(1));distance[ids]=-1
        at=int(distance.argmax())
    return np.array(ids,np.int32)


def graph_of(raw):
    s,t=raw['valid_edges'];n=len(raw['node_xyz'])
    return csr_matrix((raw['valid_weight'],(s,t)),shape=(n,n))


def parent_path(parent,node,start,limit=80):
    chain=[int(node)]
    while chain[-1]!=start:
        node=int(parent[chain[-1]])
        if node<0 or len(chain)>=limit:return None
        chain.append(node)
    return np.array(chain[::-1],np.int32)


def derive(raw,rng):
    xyz=raw['node_xyz'];start=int(raw['start_node']);g=graph_of(raw)
    approach,parent=dijkstra(g,indices=start,directed=True,return_predecessors=True)
    # A fixed 3D token selection avoids repeating FPS and device synchronizations
    # in every epoch. Tokens are actual physical nodes, never synthetic heights.
    result=dict(token_ids=fps(xyz,raw['start_xyz']))
    q=raw['query_xyz'];dz=abs(q[:,2]-raw['start_xyz'][2])>.025
    elevated=np.flatnonzero(dz);take=min(108,len(elevated))
    selected=list(rng.choice(elevated,take,replace=False)) if take else []
    other=np.setdiff1d(np.arange(len(q)),selected)
    selected.extend(rng.choice(other,RISK_QUERIES-len(selected),replace=False).tolist());rng.shuffle(selected)
    selected=np.array(selected)
    for source,target in (('query_xyz','risk_xyz'),('query_refs','risk_refs'),('query_fraction','risk_fraction'),
                          ('target_cost','risk_cost'),('target_distance','risk_distance'),
                          ('target_direction','risk_direction'),('direction_valid','risk_direction_valid')):
        result[target]=raw[source][selected]
    candidates=np.full(CANDIDATES,start,np.int32);prefix=np.zeros(CANDIDATES,np.float32)
    groups=np.full(CANDIDATES,-1,np.int32);valid=np.zeros(CANDIDATES,bool)
    allowed=np.flatnonzero(np.isfinite(approach)&(np.linalg.norm(xyz[:,:2]-xyz[start,:2],axis=1)<=3.1))
    # Cover actual expert-direction states plus other connected decision states.
    priority=[start]
    for goal in raw['goal_nodes']:
        if goal>=0 and np.isfinite(approach[goal]):
            chain=parent_path(parent,int(goal),start)
            if chain is not None:priority.extend(chain[::max(1,len(chain)//10)].tolist())
    priority.extend(rng.permutation(allowed).tolist())
    used=set();chains=[];offsets=[0];decisions=[];count=0
    for node in priority:
        node=int(node)
        if node in used:continue
        used.add(node);chain=parent_path(parent,node,start)
        if chain is None:continue
        arc=float(np.linalg.norm(np.diff(xyz[chain],axis=0),axis=1).sum())
        if arc>=2.95:continue
        begin,end=g.indptr[node:node+2];neighbors=g.indices[begin:end];weights=g.data[begin:end]
        keep=(~np.isin(neighbors,chain))&(arc+np.linalg.norm(xyz[neighbors]-xyz[node],axis=1)<=3.+1e-6)
        neighbors,weights=neighbors[keep],weights[keep]
        if len(neighbors)<2 or count+len(neighbors)>CANDIDATES:continue
        at=slice(count,count+len(neighbors));candidates[at]=neighbors;prefix[at]=approach[node]+weights
        groups[at]=len(decisions);valid[at]=True;decisions.append(node)
        chains.extend(chain.tolist());offsets.append(len(chains));count+=len(neighbors)
        if CANDIDATES-count<2:break
    if count<16:raise ValueError('too_few_decision_candidates')
    remaining=raw['node_value'][:,candidates].copy();remaining[:,~valid]=np.inf
    truth=remaining+prefix[None];optimal=np.zeros((3,CANDIDATES),bool)
    pairs=np.zeros((3,PAIRS,2),np.int32);pair_valid=np.zeros((3,PAIRS),bool)
    pair_hard=np.zeros((3,PAIRS),bool)
    for stage in range(3):
        rows=[]
        for group in range(len(decisions)):
            ids=np.flatnonzero((groups==group)&np.isfinite(truth[stage]))
            if not len(ids):continue
            optimal[stage,ids]=truth[stage,ids]<=truth[stage,ids].min()+.05
            for ai,a in enumerate(ids):
                for b in ids[ai+1:]:
                    if abs(truth[stage,a]-truth[stage,b])<=.05:continue
                    euclid=np.linalg.norm(xyz[candidates[a]]-raw['goal_xyz'][stage])-np.linalg.norm(xyz[candidates[b]]-raw['goal_xyz'][stage])
                    hard=euclid*(truth[stage,a]-truth[stage,b])<-.001
                    rows.append((int(a),int(b),bool(hard)))
        rng.shuffle(rows);rows.sort(key=lambda row:not row[2])
        for i,(a,b,hard) in enumerate(rows[:PAIRS]):pairs[stage,i]=[a,b];pair_valid[stage,i]=True;pair_hard[stage,i]=hard
    begin,end=g.indptr[start:start+2];first=g.indices[begin:end].astype(np.int32)
    result.update(candidate_nodes=candidates,candidate_prefix=prefix,candidate_group=groups,candidate_valid=valid,
                  candidate_value=remaining,branch_pairs=pairs,branch_pair_valid=pair_valid,branch_pair_hard=pair_hard,
                  candidate_optimal=optimal,decision_nodes=np.array(decisions,np.int32),
                  prefix_path_nodes=np.array(chains,np.int32),prefix_path_offsets=np.array(offsets,np.int32),
                  goal_refs=np.repeat(raw['goal_nodes'][:,None],2,axis=1).astype(np.int32),
                  goal_visible=raw['goal_nodes']>=0,start_candidates=first,start_candidate_weight=g.data[begin:end].astype(np.float32),
                  start_candidate_value=raw['node_value'][:,first])
    n_risk=int((abs(result['risk_xyz'][:,2]-raw['start_xyz'][2])>.025).sum())
    n_dec=int(((abs(xyz[candidates,2]-raw['start_xyz'][2])>.025)&valid).sum())
    stats=dict(risk_queries=RISK_QUERIES,decision_queries=int(valid.sum()),decision_groups=len(decisions),
               pairs=pair_valid.sum(1).tolist(),hard_pairs=pair_hard.sum(1).tolist(),
               nonzero_z_risk=n_risk,nonzero_z_decision=n_dec)
    return result,stats


def _derive_job(job):
    source,row,index=job
    keys=('node_xyz','node_cost','valid_edges','valid_weight','start_node','start_xyz','goal_xyz','goal_nodes','node_value',
          'query_xyz','query_refs','query_fraction','target_cost','target_distance','target_direction','direction_valid')
    with np.load(source/row['file']) as saved:raw={key:saved[key] for key in keys}
    arrays,stats=derive(raw,np.random.default_rng(np.random.SeedSequence([821111,index])))
    return index,arrays,stats


def prepare(source,output,limit=None,workers=4):
    source,output=Path(source),Path(output);output.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((source/'manifest.json').read_text())
    if not manifest['complete']:raise ValueError('Source GT windows must be complete')
    checked=json.loads((source/'validation.json').read_text())
    if not checked['passed'] or checked.get('manifest_sha256')!=sha(source/'manifest.json'):
        raise ValueError('Validate the exact source GT manifest before deriving branch labels')
    if (output/'manifest.json').exists():raise ValueError('Use a fresh v2 output directory')
    selected=manifest['windows'][:limit] if limit else manifest['windows']
    report=dict(type=DATA_TYPE,seed=821111,source_manifest=str((source/'manifest.json').resolve()),
                source_manifest_sha256=sha(source/'manifest.json'),map_sha256=manifest['map_sha256'],
                source_validation_sha256=sha(source/'validation.json'),
                config=manifest['config'],allocation=manifest['allocation'],gpmp_usage=manifest['gpmp_usage'],
                windows=[],complete=False,training_started=False,online_input_used=False,
                label_generator_sha256=sha(Path(__file__)),created_date='2026-11-25',
                label_workers=workers,query_seed_policy='SeedSequence(821111, ordered_window_index)')
    (output/'labels').mkdir(exist_ok=True)
    with mp.get_context('fork').Pool(workers) as pool:
        jobs=((source,row,i) for i,row in enumerate(selected))
        for i,arrays,stats in pool.imap(_derive_job,jobs,chunksize=4):
            row=selected[i];name=f'labels/{i:05d}.npz';np.savez_compressed(output/name,**arrays)
            report['windows'].append(dict(row,label_file=name,label_sha256=sha(output/name),v2=stats))
            if (i+1)%100==0:dump(output/'manifest.json',report);print(json.dumps(dict(windows=i+1,total=len(selected))),flush=True)
    report.update(complete=True,actual_windows=len(selected),counts=dict(Counter(r['split'] for r in selected)))
    dump(output/'manifest.json',report);print(json.dumps(dict(complete=True,windows=len(selected),manifest_sha256=sha(output/'manifest.json'))),flush=True)
