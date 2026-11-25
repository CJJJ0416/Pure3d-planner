"""Height-matched native VST graph-distance labels, with no GPMP path fitting."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np

from common.planning.native_search import DEFAULT_MAP,load_native,native_log
from common.mapping.tomogram import Tomogram


class LayerMatcher:
    """Same cost-first, then height-error rule as VST match_best_layer."""
    def __init__(self,tomo,slice_dh):
        self.tomo=tomo
        self.slice_dh=float(slice_dh)

    def _grid_cell_by_xy(self,x,y):
        if not np.isfinite([x,y]).all():
            return None
        # Preserve VST's round-around-center convention, including half-cell ties.
        shape=np.array(self.tomo.cost.shape[1:])
        offset=shape//2
        center=self.tomo.origin+offset*self.tomo.resolution
        cell=np.rint((np.array([x,y])-center)/self.tomo.resolution).astype(int)+offset
        if np.any(cell<0) or np.any(cell>=shape):
            return None
        return cell

    def match_best_layer(self,x,y,target_height):
        cell=self._grid_cell_by_xy(x,y)
        if cell is None or not np.isfinite(target_height):
            return None
        height=self.tomo.ground[:,cell[0],cell[1]]
        cost=self.tomo.cost[:,cell[0],cell[1]]
        diff=np.abs(height-target_height)
        valid=np.isfinite(height)&np.isfinite(cost)&(cost>=0)&(cost<=15.)&(diff<=self.slice_dh)
        ids=np.flatnonzero(valid)
        if not len(ids):
            return None
        order=np.lexsort((diff[ids],cost[ids]))
        return int(ids[order[0]])

    def match_cell(self,x,y,target_height):
        layer=self.match_best_layer(x,y,target_height)
        if layer is None:
            return None
        return np.r_[layer,self._grid_cell_by_xy(x,y)].astype(np.int32)


class NativeGeodesicTeacher:
    def __init__(self,tomo,slice_dh,*,body_height=.4,max_step=.3):
        self.tomo=tomo
        self.matcher=LayerMatcher(tomo,slice_dh)
        self.body_height=float(body_height)
        self.max_step=float(max_step)
        module=load_native()
        self.astar=module.Astar(module.EUCLIDEAN)
        cost=np.where(tomo.admitted,tomo.cost,50.)
        # Keep native DecideLayer and native XY edges. Disable only the gateway
        # exception that could otherwise permit costs above the declared gate.
        gateway=np.zeros_like(cost)
        flatten=lambda x:np.ascontiguousarray(x.reshape(-1,x.shape[-1]),dtype=np.float64)
        self.astar.init(15.,len(cost),tomo.resolution,0.,
                        *(flatten(x) for x in (cost,tomo.ground,gateway)))
        self.cache={}

    def match_body(self,body_xyz):
        body_xyz=np.asarray(body_xyz,dtype=float)
        if body_xyz.shape!=(3,):
            raise ValueError('Expected body XYZ in the GT scene frame')
        return self.matcher.match_cell(*body_xyz[:2],body_xyz[2]-self.body_height)

    def query(self,query_body_xyz,goal_body_xyz):
        start,goal=self.match_body(query_body_xyz),self.match_body(goal_body_xyz)
        if start is None or goal is None:
            return dict(label_valid=False,reachable=None,reason='height_or_cost_match_failed')
        key=tuple(np.r_[start,goal])
        if key in self.cache:
            cached=dict(self.cache[key],cache_hit=True)
            cached.update(query_input_body_xyz=np.asarray(query_body_xyz).tolist(),
                          goal_input_body_xyz=np.asarray(goal_body_xyz).tolist(),
                          height_error_m=float(abs(cached['query_body_xyz'][2]-query_body_xyz[2])),
                          goal_height_error_m=float(abs(cached['goal_body_xyz'][2]-goal_body_xyz[2])))
            return cached
        xyz=self.tomo.xyz(np.vstack((start,goal))).astype(float)
        body=xyz+np.array([0.,0.,self.body_height])
        result=dict(query_cell=start.tolist(),goal_cell=goal.tolist(),query_body_xyz=body[0].tolist(),
                    goal_body_xyz=body[1].tolist(),height_error_m=float(abs(body[0,2]-query_body_xyz[2])),
                    goal_height_error_m=float(abs(body[1,2]-goal_body_xyz[2])),cache_hit=False,
                    query_input_body_xyz=np.asarray(query_body_xyz).tolist(),
                    goal_input_body_xyz=np.asarray(goal_body_xyz).tolist())
        if np.linalg.norm(xyz[0]-xyz[1])<.025:
            result.update(label_valid=True,reachable=True,reason='same_physical_node',distance_m=0.,
                          physical_path_length_m=0.,path_cells=start[None].tolist(),max_edge_height_m=0.)
        elif not self.astar.search(start[[0,2,1]],goal[[0,2,1]]):
            result.update(label_valid=True,reachable=False,reason='native_no_route',distance_m=None)
        else:
            suffix=np.asarray(self.astar.get_result_matrix(),dtype=np.int32).reshape(-1,3)
            cells=np.vstack((start,suffix))
            path=self.tomo.xyz(cells).astype(float)
            maximum=float(np.abs(np.diff(path[:,2])).max()) if len(path)>1 else 0.
            endpoint=np.linalg.norm(path[-1]-xyz[1])<.025
            traversable=bool(self.tomo.admitted[tuple(cells.T)].all())
            valid=endpoint and traversable and maximum<=self.max_step+1e-6
            integer_path=np.c_[np.trunc(path[:,2]/self.tomo.resolution).astype(int),cells[:,1:]]
            graph_length=float(np.linalg.norm(np.diff(integer_path,axis=0),axis=1).sum()*self.tomo.resolution)
            physical=float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum())
            result.update(label_valid=bool(valid),reachable=True if valid else None,
                reason='ok' if valid else 'native_path_audit_failed',
                distance_m=graph_length if valid else None,physical_path_length_m=physical,
                max_edge_height_m=maximum,path_cells=cells.tolist())
        self.cache[key]=result.copy()
        return result


def review(source,output,groups=4,seed=821111):
    output.mkdir(parents=True,exist_ok=False)
    with source.open('rb') as stream:
        payload=pickle.load(stream)
    tomo=Tomogram.read(source)
    excluded=[]
    scene_file=source.with_name('scene.json')
    if scene_file.exists():
        scene=json.loads(scene_file.read_text())
        x,y=np.indices(tomo.cost.shape[1:])
        xy=tomo.origin+np.stack((x,y),axis=-1)*tomo.resolution
        for stair in scene.get('stairs',[]):
            if stair['kind']!='spiral':
                continue
            yaw=np.deg2rad(stair['rotation_world_deg']-stair['rotation_deg'])
            c,s=np.cos(yaw),np.sin(yaw)
            local=(xy-np.asarray(stair['center_world_xyz'])[:2])@np.array([[c,-s],[s,c]])
            mask=(np.abs(local)<=np.asarray(stair['footprint_m'])/2+.1).all(axis=-1)
            tomo.cost[:,mask]=50.
            excluded.append(stair['id'])
    rng=np.random.default_rng(seed)
    column=np.argwhere(tomo.admitted.any(axis=0))
    pairs=[]
    for x,y in rng.permutation(column):
        layers=np.flatnonzero(tomo.admitted[:,x,y])
        heights=tomo.ground[layers,x,y]
        order=np.argsort(heights)
        if heights[order[-1]]-heights[order[0]]<1.:
            continue
        chosen=[layers[order[0]],layers[order[-1]]]
        pairs.append((x,y,chosen))
        if len(pairs)>=groups:
            break
    rows=[]
    with native_log(output/'native.log'):
        teacher=NativeGeodesicTeacher(tomo,float(payload['slice_dh']))
        for group,(x,y,layers) in enumerate(pairs):
            # Same query and identical goal XY, with two actual physical heights.
            low=tomo.xyz([[layers[0],x,y]])[0]+[0.,0.,teacher.body_height]
            for layer in layers:
                goal=tomo.xyz([[layer,x,y]])[0]+[0.,0.,teacher.body_height]
                row=teacher.query(low,goal)
                row.update(group=group,goal_height=float(goal[2]))
                rows.append(row)
    report=dict(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        seed=seed,frame='GT scene coordinates, Z up',body_height_m=teacher.body_height,
        cost_threshold_raw=15.,native_step_cost_weight=0.,gap_edges=False,
        excluded_connectors=excluded,
        scene_sha256=hashlib.sha256(scene_file.read_bytes()).hexdigest() if scene_file.exists() else None,
        curriculum_mask='spiral XY footprints with 0.1 m margin excluded on all layers',
        distance_definition='native VST height-discretized 3D graph path length in metres',
        approximation='graph geodesic approximation; physical XYZ path length recorded separately',
        endpoint_matching='VST cost-first then height error within slice_dh',
        gpmp_matching_loss=False,queries=rows,counts=dict(Counter(r['reason'] for r in rows)))
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(counts=report['counts'],rows=[{k:r.get(k) for k in
        ('group','goal_height','distance_m','reason','max_edge_height_m')} for r in rows])),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--map',type=Path,default=DEFAULT_MAP)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--groups',type=int,default=4)
    args=p.parse_args()
    review(args.map,args.output,args.groups)


if __name__=='__main__':
    main()
