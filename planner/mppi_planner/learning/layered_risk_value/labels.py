"""Surface-topology risk labels and local, cost-weighted reverse values."""
import heapq
import hashlib
from pathlib import Path
import numpy as np
from scipy.sparse.csgraph import dijkstra
from .config import Config


def propagate(graph,seeds,group,limit):
    distance=np.full(len(group),np.inf);queue=[]
    for node,value in seeds.items():
        distance[node]=value;heapq.heappush(queue,(value,node))
    while queue:
        value,node=heapq.heappop(queue)
        if value!=distance[node] or value>limit:continue
        for pos in range(graph.indptr[node],graph.indptr[node+1]):
            target=int(graph.indices[pos]);candidate=value+graph.data[pos]
            if group[node]==group[target] and candidate<distance[target] and candidate<=limit:
                distance[target]=candidate;heapq.heappush(queue,(candidate,target))
    return distance


def risk(graph,cfg=Config()):
    low=graph.cost<=cfg.cost_limit/cfg.cost_scale+1e-7
    edges=graph.geometry.tocoo();boundary=low[edges.row]!=low[edges.col];seeds={}
    for node,value in zip(edges.row[boundary],edges.data[boundary]/2):
        seeds[int(node)]=min(seeds.get(int(node),np.inf),float(value))
    unsigned=propagate(graph.geometry,seeds,low,cfg.distance_limit)
    signed=np.where(low,unsigned,-unsigned)
    distance=np.clip(signed,-cfg.distance_limit,cfg.distance_limit).astype(np.float32)
    direction=np.zeros_like(graph.xyz);valid=np.zeros(len(low),bool)
    for i in np.flatnonzero(np.isfinite(signed)&(np.abs(signed)<cfg.distance_limit-.02)):
        neighbors=graph.geometry.indices[graph.geometry.indptr[i]:graph.geometry.indptr[i+1]]
        known=np.isfinite(signed[neighbors])&(np.abs(signed[neighbors])<cfg.distance_limit)
        neighbors=neighbors[known]
        if len(neighbors)<2:continue
        delta=(graph.xyz[neighbors]-graph.xyz[i]).astype(float)
        difference=(signed[neighbors]-signed[i]).astype(float)
        weight=1/np.maximum(np.linalg.norm(delta,axis=1),.05)
        gradient=np.linalg.solve(delta.T@(weight[:,None]*delta)+1e-4*np.eye(3),delta.T@(weight*difference))
        norm=np.linalg.norm(gradient)
        if norm>.05:
            direction[i]=gradient/norm;valid[i]=True
    return dict(cost=graph.cost.copy(),distance=distance,direction=direction,direction_valid=valid)


def values(graph,start,goals):
    approach=dijkstra(graph.valid,directed=True,indices=start)
    result=[]
    for goal in goals:
        remaining=(dijkstra(graph.valid.T.tocsr(),directed=True,indices=int(goal)) if goal>=0 else np.full(len(graph.xyz),np.inf))
        result.append(remaining)
    return np.asarray(result,np.float32),np.asarray(approach,np.float32)


class LabelCache:
    """Risk per physical map, reverse value per map/goal, approach per start.

    Keys include the exact cropped physical graph and label implementation.
    A different mask, cost, layer, or graph can never reuse old labels.
    """
    def __init__(self,root,cfg=Config()):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);self.cfg=cfg
        self.signature=hashlib.sha256(Path(__file__).read_bytes()+repr(cfg).encode()).digest()
        self.hits=0;self.misses=0

    def key(self,graph):
        digest=hashlib.sha256(self.signature)
        for a in (graph.xyz,graph.cost,graph.geometry.indptr,graph.geometry.indices,graph.geometry.data,
                  graph.valid.indptr,graph.valid.indices,graph.valid.data):
            digest.update(np.ascontiguousarray(a).tobytes())
        return digest.hexdigest()

    def get(self,name,compute):
        path=self.root/(name+'.npz')
        if path.is_file():
            with np.load(path) as saved:result={k:saved[k] for k in saved.files}
            self.hits+=1;return result
        result=compute();temporary=path.with_suffix('.tmp')
        with temporary.open('wb') as f:np.savez_compressed(f,**result)
        temporary.replace(path);self.misses+=1;return result

    def labels(self,graph,start,goals):
        key=self.key(graph)
        risks=self.get(key+'_risk',lambda:risk(graph,self.cfg))
        approach=self.get(key+f'_start_{start}',lambda:dict(value=dijkstra(graph.valid,directed=True,indices=start)))['value']
        remaining=[]
        for goal in goals:
            goal=int(goal)
            if goal<0:remaining.append(np.full(len(graph.xyz),np.inf));continue
            remaining.append(self.get(key+f'_goal_{goal}',lambda:dict(value=dijkstra(graph.valid.T.tocsr(),directed=True,indices=goal)))['value'])
        return risks,np.asarray(remaining,np.float32),np.asarray(approach,np.float32),key


def sample_queries(graph,start,rng,cfg=Config()):
    delta=graph.xyz-graph.xyz[start]
    allowed=(np.abs(delta[:,:2])<=cfg.query_xy_extent).all(1)&(np.abs(delta[:,2])<=cfg.query_z_extent)
    ids=np.flatnonzero(allowed)
    if len(ids)<8:raise ValueError("too_few_query_nodes")
    sloped=ids[np.abs(delta[ids,2])>.025]
    boundary=ids[(graph.cost[ids]>.2)&(graph.cost[ids]<1.)]
    # Real 3D nodes only. Replacement samples are recorded and never invent heights.
    special=min(cfg.queries//2,len(sloped))
    selected=list(rng.choice(sloped,special,replace=False)) if special else []
    take=min(cfg.queries//4,len(boundary));selected.extend(rng.choice(boundary,take,replace=False).tolist())
    selected.extend(rng.choice(ids,cfg.queries-len(selected),replace=len(ids)<cfg.queries-len(selected)).tolist())
    rng.shuffle(selected)
    return np.asarray(selected,np.int32)
