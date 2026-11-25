"""Entity split and mutually exclusive physical-surface ownership."""
import numpy as np

SPLITS=("train","validation","test")


def assign(scene,seed):
    rng=np.random.default_rng(seed);out={}
    straight=sorted(s['id'] for s in scene['stairs'] if s['kind']=='straight')
    ramps=sorted(s['id'] for s in scene['stairs'] if s['kind']=='ramp')
    straight=list(rng.permutation(straight));ramps=list(rng.permutation(ramps))
    for i,name in enumerate(straight):out[name]='train' if i<2 else ('validation' if i==2 else 'test')
    for i,name in enumerate(ramps):out[name]='train' if i==0 else 'test'
    for stair in scene['stairs']:
        if stair['kind']=='switchback':out[stair['id']]='train'
        if stair['kind']=='spiral':out[stair['id']]='excluded'
    return out


def rectangle(xy,stair,padding=0.):
    yaw=np.deg2rad(stair['rotation_world_deg']-stair['rotation_deg']);c,s=np.cos(yaw),np.sin(yaw)
    local=(xy-np.asarray(stair['center_world_xyz'])[:2])@np.array([[c,-s],[s,c]])
    half=np.asarray(stair['footprint_m'])/2+padding
    return (np.abs(local)<=half).all(-1),np.max(np.abs(local)/half,axis=-1)


def ownership(tomo,scene,allocation,seed):
    x,y=np.indices(tomo.cost.shape[1:]);xy=tomo.origin+np.stack((x,y),-1)*tomo.resolution
    tile=np.floor(xy/12.).astype(np.int64)
    bucket=((tile[...,0]*73856093)^(tile[...,1]*19349663)^seed)%20
    flat=np.where(bucket<14,0,np.where(bucket<17,1,2)).astype(np.int8)
    owner=np.broadcast_to(flat,tomo.cost.shape).copy();entity=np.full(tomo.cost.shape,-1,np.int16)
    best=np.full(tomo.cost.shape,np.inf,np.float32);excluded=np.zeros(tomo.cost.shape,bool)
    floor={v['floor']:v['z_m'] for v in scene['floors']}
    for index,stair in enumerate(scene['stairs']):
        inside,radial=rectangle(xy,stair,padding=.6 if stair['kind']=='spiral' else 2.)
        low,high=floor[stair['from_floor']],floor[stair['to_floor']]
        z=tomo.ground;valid=inside[None]&(z>=low-.15)&(z<=high+.15)
        if allocation[stair['id']]=='excluded':excluded|=valid;continue
        score=radial[None]+.15*np.abs(z-(low+high)/2)/max(high-low,.1)
        use=valid&(score<best);best[use]=np.broadcast_to(score,z.shape)[use]
        owner[use]=SPLITS.index(allocation[stair['id']]);entity[use]=index
    owner[excluded]=-1;entity[excluded]=-2
    owner[~np.isfinite(tomo.ground)]=-1
    return owner,entity
