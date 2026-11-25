"""Crop an existing GT Tomogram, preserve physical layers, export native edges."""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from common.planning.native_search import load_native
from common.mapping.tomogram import Tomogram
from .config import Config


def crop(tomo, body, allowed=None, cfg=Config()):
    radius = int(round(cfg.width/(2*tomo.resolution)))
    center = np.rint((np.asarray(body[:2])-tomo.origin)/tomo.resolution).astype(int)
    low = center-radius; high = center+radius+1
    shape = (len(tomo.cost), 2*radius+1, 2*radius+1)
    costs = np.full(shape, np.nan, np.float32); heights = np.full_like(costs, np.nan)
    a = np.maximum(low, 0); b = np.minimum(high, tomo.cost.shape[1:])
    src = (slice(None), slice(a[0],b[0]), slice(a[1],b[1]))
    dst = (slice(None), slice(a[0]-low[0],b[0]-low[0]), slice(a[1]-low[1],b[1]-low[1]))
    costs[dst] = tomo.cost[src]; heights[dst] = tomo.ground[src]
    if allowed is not None:
        keep = np.zeros(shape, bool);keep[dst] = allowed[src]
        costs[~keep] = np.nan;heights[~keep] = np.nan
    keep = (heights+cfg.body_height >= body[2]-cfg.height/2) & (heights+cfg.body_height <= body[2]+cfg.height/2)
    costs[~keep] = np.nan;heights[~keep] = np.nan
    return Tomogram(costs, heights, tomo.origin+low*tomo.resolution, tomo.resolution), low


@dataclass
class Graph:
    tomo: object
    xyz: np.ndarray
    cost: np.ndarray
    alias: np.ndarray
    representative: np.ndarray
    geometry: object
    valid: object
    source: np.ndarray
    target: np.ndarray
    length: np.ndarray

    def match(self, body, height_tolerance=.075, xy_tolerance=.15):
        delta = self.xyz-np.asarray(body)
        distance = np.linalg.norm(delta[:,:2],axis=1)
        ids = np.flatnonzero((distance <= xy_tolerance+1e-6)&(np.abs(delta[:,2]) <= height_tolerance)&(self.cost <= .3+1e-7))
        if not len(ids):return -1
        return int(ids[np.lexsort((self.cost[ids],distance[ids],np.abs(delta[ids,2])))[0]])


def physical_nodes(tomo, cfg):
    alias = np.full(tomo.cost.shape,-1,np.int32);xyz=[];cost=[];representative=[]
    valid = np.isfinite(tomo.cost)&np.isfinite(tomo.ground)&(tomo.cost>=0)&(tomo.cost<=cfg.cost_scale)
    for x,y in np.argwhere(valid.any(0)):
        layers=np.flatnonzero(valid[:,x,y]);layers=layers[np.argsort(tomo.ground[layers,x,y],kind="stable")]
        begin=0
        while begin<len(layers):
            end=begin+1
            while end<len(layers) and tomo.ground[layers[end],x,y]-tomo.ground[layers[begin],x,y] <= cfg.merge_height+1e-7:end+=1
            group=layers[begin:end];values=tomo.cost[group,x,y]
            layer=int(group[np.argmin(values)]);node=len(xyz)
            xyz.append([*(tomo.origin+np.array([x,y])*tomo.resolution),tomo.ground[layer,x,y]+cfg.body_height])
            cost.append(tomo.cost[layer,x,y]/cfg.cost_scale);representative.append([layer,x,y]);alias[group,x,y]=node
            begin=end
    return np.asarray(xyz,np.float32).reshape(-1,3),np.asarray(cost,np.float32),alias,np.asarray(representative,np.int32).reshape(-1,3)


def native_edges(tomo, alias, xyz, threshold, cfg):
    native=load_native().Astar()
    cost=np.where(np.isfinite(tomo.cost),tomo.cost,cfg.cost_scale)
    ground=np.where(np.isfinite(tomo.cost),tomo.ground,np.nan)
    flatten=lambda a:np.ascontiguousarray(a.reshape(-1,a.shape[-1]),np.float64)
    native.init(threshold,len(cost),tomo.resolution,0.,*(flatten(a) for a in (cost,ground,np.zeros_like(cost))))
    edges=np.asarray(native.export_directed_graph()).reshape(-1,7)
    if not len(edges):return np.empty(0,int),np.empty(0,int)
    a,b=edges[:,:3].astype(int),edges[:,3:6].astype(int)
    source,target=alias[tuple(a.T)],alias[tuple(b.T)]
    keep=(source>=0)&(target>=0)&(source!=target)
    source,target,a,b=source[keep],target[keep],a[keep],b[keep]
    keep=(np.abs(xyz[source,2]-xyz[target,2])<=cfg.max_step+1e-6)
    # Two parallel surfaces observed in both columns are separate layers even
    # when their separation is smaller than max_step. Native cost-first layer
    # switching must not turn a thin plate into a ramp between its faces.
    at_source=tomo.ground[:,a[:,1],a[:,2]].T+cfg.body_height
    at_target=tomo.ground[:,b[:,1],b[:,2]].T+cfg.body_height
    source_has_target=(np.isfinite(at_source)&(abs(at_source-xyz[target,2,None])<=cfg.merge_height)).any(1)
    target_has_source=(np.isfinite(at_target)&(abs(at_target-xyz[source,2,None])<=cfg.merge_height)).any(1)
    crossing=(abs(xyz[source,2]-xyz[target,2])>cfg.merge_height)&source_has_target&target_has_source
    keep &= ~crossing
    diagonal=(a[:,1]!=b[:,1])&(a[:,2]!=b[:,2])
    for x,y in ((a[:,1],b[:,2]),(b[:,1],a[:,2])):
        z=tomo.ground[:,x,y].T+cfg.body_height;c=tomo.cost[:,x,y].T
        corners=(np.isfinite(z)&np.isfinite(c)&(c>=0)&(c<=threshold)
                 &(np.abs(z-xyz[source,2,None])<=cfg.max_step+1e-6)
                 &(np.abs(z-xyz[target,2,None])<=cfg.max_step+1e-6)).any(1)
        keep &= ~diagonal|corners
    pairs=np.unique(np.c_[source[keep],target[keep]],axis=0)
    return pairs[:,0],pairs[:,1]


def build(tomo,cfg=Config()):
    xyz,cost,alias,representative=physical_nodes(tomo,cfg)
    if len(xyz)<2:raise ValueError("too_few_physical_nodes")
    gsrc,gdst=native_edges(tomo,alias,xyz,cfg.cost_scale,cfg)
    length=np.linalg.norm(xyz[gsrc]-xyz[gdst],axis=1)
    geom=coo_matrix((length,(gsrc,gdst)),shape=(len(xyz),len(xyz))).tocsr()
    geom=geom.maximum(geom.T)
    source,target=native_edges(tomo,alias,xyz,cfg.cost_limit,cfg)
    length=np.linalg.norm(xyz[source]-xyz[target],axis=1)
    # Threshold-dependent native matching can choose a different legal neighbor.
    # Keep every admitted physical edge in the geometry query domain as well.
    admitted_geometry=coo_matrix((length,(source,target)),shape=geom.shape).tocsr()
    geom=geom.maximum(admitted_geometry).maximum(admitted_geometry.T)
    weights=length*(1+4*(cost[source]+cost[target])/2)
    valid=coo_matrix((weights,(source,target)),shape=geom.shape).tocsr()
    return Graph(tomo,xyz,cost,alias,representative,geom,valid,source,target,length)


def validate_edges(graph,cfg=Config()):
    s,t=graph.source,graph.target
    if not len(s):return
    assert np.all(graph.cost[s]<=cfg.cost_limit/cfg.cost_scale+1e-7)
    assert np.all(graph.cost[t]<=cfg.cost_limit/cfg.cost_scale+1e-7)
    assert np.all(np.abs(graph.xyz[s,2]-graph.xyz[t,2])<=cfg.max_step+1e-6)
    assert np.all(np.linalg.norm(graph.xyz[s,:2]-graph.xyz[t,:2],axis=1)>1e-6)
