"""Random cost-distance supervision. No path, goal or expert-velocity dependency."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree


class CostDistanceTeacher:
    def __init__(self,cost,origin,resolution,*,robot_radius=.15,cost_threshold=.3):
        self.cost=np.asarray(cost,dtype=float)
        if self.cost.ndim!=2 or min(self.cost.shape)<2 or resolution<=0 or robot_radius<0:
            raise ValueError('Expected a cost plane, positive resolution and nonnegative robot radius')
        self.cost=np.where(np.isfinite(self.cost)&(self.cost>=0)&(self.cost<=1),self.cost,1.)
        self.origin=np.asarray(origin,dtype=float)[:2]
        self.resolution=float(resolution)
        self.robot_radius=float(robot_radius)
        self.threshold=float(cost_threshold)
        ids=np.argwhere(self.cost>cost_threshold+1e-7)
        self.points=self.origin+ids*self.resolution
        self.tree=cKDTree(self.points) if len(ids) else None
        low=np.argwhere(self.cost<=cost_threshold+1e-7)
        self.low_points=self.origin+low*self.resolution
        self.low_tree=cKDTree(self.low_points) if len(low) else None
        self.lower=self.origin-self.resolution/2
        self.upper=self.origin+(np.array(self.cost.shape)-.5)*self.resolution

    def query(self,xy):
        xy=np.asarray(xy,dtype=float).reshape(-1,2)
        if not np.isfinite(xy).all():
            raise ValueError('Query positions must be finite')
        grid=(xy-self.origin)/self.resolution
        raw=map_coordinates(self.cost,grid.T,order=0,mode='nearest')
        inside=((xy>=self.lower)&(xy<=self.upper)).all(axis=1)
        raw[~inside]=1.
        boundary=np.c_[xy-self.lower,self.upper-xy]
        edge=boundary.argmin(axis=1)
        border=boundary.min(axis=1)-self.robot_radius
        directions=np.array([[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]])
        gradient=directions[edge]
        distance=border.copy()
        ordered_boundary=np.sort(boundary,axis=1)
        gradient_valid=ordered_boundary[:,1]-ordered_boundary[:,0]>1e-5
        if self.tree is not None:
            d,idx=self.tree.query(xy,k=2)
            margin=d[:,0]-self.robot_radius-np.sqrt(2)*self.resolution/2
            use=margin<border
            relative=xy-self.points[idx[:,0]]
            away=relative/np.maximum(d[:,0,None],1e-10)
            gradient=np.where(use[:,None],away,gradient)
            distance=np.minimum(border,margin)
            gradient_valid &= (~use)|((d[:,0]>1e-6)&(d[:,1]-d[:,0]>1e-5))
            gradient_valid &= np.abs(margin-border)>1e-5
        occupied=raw>self.threshold+1e-7
        if self.low_tree is not None and occupied.any():
            d,idx=self.low_tree.query(xy,k=2)
            direction=(self.low_points[idx[:,0]]-xy)/np.maximum(d[:,0,None],1e-10)
            # Inside a region, recover toward the closest low-cost region, not
            # away from one arbitrary high-cost voxel in a dense interior.
            distance=np.where(occupied,-d[:,0]-self.robot_radius,distance)
            gradient=np.where(occupied[:,None],direction,gradient)
            gradient_valid=np.where(occupied,(d[:,0]>1e-6)&(d[:,1]-d[:,0]>1e-5),gradient_valid)
        elif occupied.any():
            distance[occupied]=-1.-self.robot_radius
            gradient[occupied]=0.
            gradient_valid[occupied]=False
        # Outside the map, unknown is high cost. Avoid extrapolated free clearance.
        distance[~inside]=-self.robot_radius
        gradient[~inside]=0.
        gradient_valid[~inside]=False
        return dict(distance=distance.astype(np.float32),cost=raw.astype(np.float32),
                    gradient=gradient.astype(np.float32),gradient_valid=gradient_valid)


def generate(maps,output,windows=64,queries=128,seed=821111):
    output.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(seed)
    report=dict(type='random_cost_distance_v2',seed=seed,robot_radius_m=.15,
                cost_threshold=.3,source='GT gravity-projected tomography cost planes',
                gpmp_dependency=False,goal_dependency=False,path_matching_loss=False,
                distance_limit_m=1.,query_extent_m=1.8,splits={})
    axis=(np.arange(65)-32)*.1
    px,py=np.meshgrid(axis,axis,indexing='ij')
    patch_xy=np.c_[px.ravel(),py.ravel()]
    for split in ('train','validation','test'):
        path=maps/f'{split}_map.npz'
        with np.load(path,allow_pickle=False) as data:
            teacher=CostDistanceTeacher(data['plane_cost'],data['origin'],float(data['resolution']))
        centers=teacher.origin+np.argwhere(teacher.cost<=teacher.threshold)*teacher.resolution
        if not len(centers):
            raise ValueError(f'No low-cost reference positions in {split}')
        collected=[]
        for _ in range(windows):
            center=centers[rng.integers(len(centers))]
            yaw=rng.uniform(-np.pi,np.pi)
            c,s=np.cos(yaw),np.sin(yaw)
            rotation=np.array([[c,-s],[s,c]])
            # Queries retain >=1.4 m context on all sides. Unseen distant hazards
            # cannot change the truncated 1 m distance target.
            q=rng.uniform(-1.8,1.8,(queries,2))
            result=teacher.query(center+q@rotation.T)
            censored=result['distance']>=report['distance_limit_m']
            result['distance']=np.minimum(result['distance'],report['distance_limit_m'])
            result['gradient_valid'] &= ~censored
            result['gradient'][censored]=0.
            result['censored']=censored
            result['gradient']=result['gradient']@rotation
            patch=teacher.query(center+patch_xy@rotation.T)['cost'].reshape(65,65)
            collected.append(dict(patch=patch.astype(np.float16),query_xy=q.astype(np.float32),
                                  center_world_xy=center,yaw=yaw,**result))
        arrays={k:np.asarray([x[k] for x in collected]) for k in collected[0]}
        np.savez_compressed(output/f'{split}.npz',**arrays)
        report['splits'][split]=dict(windows=windows,queries=windows*queries,
            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            positive_clearance_fraction=float((arrays['distance']>0).mean()),
            high_cost_fraction=float((arrays['cost']>teacher.threshold).mean()),
            valid_gradient_fraction=float(arrays['gradient_valid'].mean()))
    (output/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--maps',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--windows',type=int,default=64)
    p.add_argument('--queries',type=int,default=128)
    args=p.parse_args()
    generate(args.maps,args.output,args.windows,args.queries)


if __name__=='__main__':
    main()
