"""Prepare the complete GT terrain and the fixed-height cost plane for interactive MPC."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np

from planner.costnav_mpc.configs.defaults import Config,dump
from common.planning.native_search import DEFAULT_MAP
from planner.costnav_mpc.geometry.projection import gravity_projected_cost


def prepare(source,output,z=.45):
    output.mkdir(parents=True,exist_ok=True)
    with source.open('rb') as stream: payload=pickle.load(stream)
    fields=np.asarray(payload['data'])
    cost,ground,ceiling=fields[0],fields[3],fields[4]
    resolution=float(payload['resolution'])
    if not np.isclose(resolution,Config().resolution): raise ValueError('Expected 0.1 m VST data')
    origin=np.asarray(payload['center'])-(np.array(cost.shape[1:])//2)*resolution
    plane,valid,support=gravity_projected_cost(cost,ground,np.array([z]))
    plane=plane[...,0];valid=valid[...,0];support=support[...,0]
    free=np.any(np.isfinite(ground)&np.isfinite(ceiling)&(z>ground+.01)&(z<ceiling-.01),axis=0)
    plane[~free]=1.
    scene=json.loads(source.with_name('scene.json').read_text())
    ix,iy=np.indices(plane.shape);xy=origin+np.stack((ix,iy),axis=-1)*resolution
    excluded=[]
    for stair in scene['stairs']:
        if stair['kind']!='spiral':continue
        angle=np.deg2rad(stair['rotation_world_deg']-stair['rotation_deg'])
        c,s=np.cos(angle),np.sin(angle)
        local=(xy-stair['center_world_xyz'][:2])@np.array([[c,-s],[s,c]])
        mask=(np.abs(local)<=np.asarray(stair['footprint_m'])/2+.1).all(-1)
        plane[mask]=1.;excluded.append(stair['id'])
    np.savez_compressed(output/'map.npz',origin=np.r_[origin,.05],resolution=resolution,
        plane_cost=plane,source_ground=ground,source_cost=cost,projected_height=support)
    # Visual geometry is sampled independently. Planning keeps the original grid.
    clouds=[]
    for height in [ground,ceiling]:
        h=height[:,::2,::2];cc=cost[:,::2,::2]
        l,x,y=np.where(np.isfinite(h))
        clouds.append(np.c_[origin+np.c_[x,y]*(2*resolution),h[l,x,y],
                            np.clip(np.nan_to_num(cc[l,x,y],nan=50.)/50.,0,1),l])
    geometry=np.concatenate(clouds).astype(np.float32)
    _,ids=np.unique(np.rint(geometry[:,:3]/.1).astype(np.int32),axis=0,return_index=True)
    geometry=geometry[ids]
    geometry=geometry[::max(1,int(np.ceil(len(geometry)/50000)))]
    np.savez_compressed(output/'geometry.npz',cloud=geometry)
    report=dict(source=str(source.resolve()),sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        frame='world',fixed_body_z=z,resolution=resolution,shape=list(cost.shape),origin=origin.tolist(),
        extent=[origin.tolist(),(origin+(np.array(plane.shape)-1)*resolution).tolist()],
        missing_cost=1.,excluded_spiral_ids=excluded,geometry_display_points=len(geometry),
        planning='complete GT extent, fixed Z, original 0.1 m grid')
    dump(output/'map.json',report);print(json.dumps(report),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,default=DEFAULT_MAP)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--z',type=float,default=.45)
    a=p.parse_args();prepare(a.source,a.output,a.z)


if __name__=='__main__':main()
