"""GT context and native VST reverse distance fields. No reference-path costs."""
from time import perf_counter
import numpy as np
from scipy.ndimage import map_coordinates,distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from planner.mppi_planner.mppi_opt.config import Config
from planner.mppi_planner.plan_env.distance_teacher import CostDistanceTeacher
from planner.mppi_planner.plan_env.geodesic_teacher import NativeGeodesicTeacher
from common.mapping.tomogram import Tomogram


class Scene:
    def __init__(self,path,cfg=Config(),*,build_graph=True):
        self.cfg=cfg
        with np.load(path) as d:
            self.origin=d['origin'][:2].astype(float)
            self.cost=d['plane_cost'].astype(float)
            self.ground=d['source_ground'].astype(float)
            self.layer_cost=d['source_cost'].astype(float)
        self.teacher=CostDistanceTeacher(self.cost,self.origin,cfg.resolution,robot_radius=cfg.radius)
        # Preserve excluded/unknown columns from the saved map.
        cost=self.layer_cost.copy()
        cost[:,self.cost>=1.-1e-6]=50.
        self.tomo=Tomogram(cost,self.ground,self.origin,cfg.resolution)
        self.graph_seconds=0.
        self.cache={}
        if build_graph:
            self._build_graph()

    def _build_graph(self):
        cfg=self.cfg
        cost=self.tomo.cost
        self.native=NativeGeodesicTeacher(self.tomo,.5,body_height=cfg.body_height)
        before=perf_counter()
        edges=np.asarray(self.native.astar.export_directed_graph())
        source,target=edges[:,:3].astype(int),edges[:,3:6].astype(int)
        keep=(np.abs(self.ground[tuple(source.T)]-self.ground[tuple(target.T)])<=.300001)
        source,target,weights=source[keep],target[keep],edges[keep,6]*cfg.resolution
        self.shape=cost.shape
        self.src=np.ravel_multi_index(source.T,self.shape)
        self.dst=np.ravel_multi_index(target.T,self.shape)
        count=cost.size
        self.reverse=coo_matrix((weights,(self.dst,self.src)),shape=(count,count)).tocsr()
        self.graph_seconds=perf_counter()-before

    def raw(self,xy):
        points=np.asarray(xy).reshape(-1,2)
        grid=(points-self.origin)/self.cfg.resolution
        return map_coordinates(self.cost,grid.T,order=0,mode='constant',cval=1.)

    def patch(self,center):
        axis=(np.arange(self.cfg.patch_size)-self.cfg.patch_size//2)*self.cfg.resolution
        x,y=np.meshgrid(axis,axis,indexing='ij')
        points=center[:2]+np.c_[x.ravel(),y.ravel()]
        raw=self.raw(points)
        grid=np.rint((points-self.origin)/self.cfg.resolution).astype(int)
        inside=((grid>=0)&(grid<self.cost.shape)).all(axis=1)
        height=np.zeros(len(points))
        valid=np.zeros(len(points),dtype=bool)
        cell=grid[inside]
        surfaces=self.ground[:,cell[:,0],cell[:,1]]
        below=np.isfinite(surfaces)&(surfaces<=center[2]+1e-7)
        z=np.max(np.where(below,surfaces,-np.inf),axis=0)
        known=np.isfinite(z)
        valid[np.flatnonzero(inside)[known]]=True
        height[np.flatnonzero(inside)[known]]=z[known]+self.cfg.body_height-center[2]
        return np.stack((raw,height,valid)).reshape(3,self.cfg.patch_size,self.cfg.patch_size).astype(np.float32)

    def goal_field(self,goal,query_z=.45):
        if not hasattr(self,'native'):
            self._build_graph()
        cell=self.native.match_body(goal)
        if cell is None:
            raise ValueError('Goal has no valid height/cost match')
        key=(*cell,float(query_z))
        if key not in self.cache:
            start=perf_counter()
            l,x,y=cell
            aliases=np.flatnonzero(self.tomo.admitted[:,x,y]&
                (np.abs(self.ground[:,x,y]-self.ground[l,x,y])<=.025))
            ids=np.ravel_multi_index((aliases,np.full(len(aliases),x),np.full(len(aliases),y)),self.shape)
            values=dijkstra(self.reverse,directed=True,indices=ids,min_only=True).reshape(self.shape)
            # Match each physical plane cell using the same cost-first rule.
            height=np.abs(self.ground-(query_z-self.cfg.body_height))
            eligible=self.tomo.admitted&(height<=.5)
            minimum=np.where(eligible,self.layer_cost,np.inf).min(axis=0)
            ranking=np.where(eligible&(self.layer_cost==minimum),height,np.inf)
            layer=ranking.argmin(axis=0)
            ix,iy=np.indices(self.cost.shape)
            plane=values[layer,ix,iy]
            plane[~eligible.any(axis=0)]=np.inf
            self.cache[key]=GoalField(plane,self.origin,self.cfg.resolution,goal.copy(),
                                      perf_counter()-start,values,cell)
        return self.cache[key]


class GoalField:
    def __init__(self,plane,origin,resolution,goal,seconds,values=None,cell=None):
        self.reachable=np.isfinite(plane)
        if not self.reachable.any():
            raise ValueError('Empty reachable goal field')
        distance,nearest=distance_transform_edt(~self.reachable,return_indices=True)
        self.plane=np.where(self.reachable,plane,plane[tuple(nearest)]+distance*resolution)
        self.origin=origin
        self.resolution=resolution
        self.goal=goal
        self.prepare_seconds=seconds
        self.values=values
        self.cell=cell

    def query(self,xy):
        xy=np.asarray(xy).reshape(-1,2)
        uv=(xy-self.origin)/self.resolution
        i=np.floor(uv).astype(int)
        i=np.clip(i,0,np.array(self.plane.shape)-2)
        t=np.clip(uv-i,0,1)
        x,y=i.T; a,b=t.T
        f00=self.plane[x,y]; f10=self.plane[x+1,y]
        f01=self.plane[x,y+1]; f11=self.plane[x+1,y+1]
        value=(1-a)*(1-b)*f00+a*(1-b)*f10+(1-a)*b*f01+a*b*f11
        gradient=np.c_[((1-b)*(f10-f00)+b*(f11-f01)),
                        ((1-a)*(f01-f00)+a*(f11-f10))]/self.resolution
        return value,gradient
