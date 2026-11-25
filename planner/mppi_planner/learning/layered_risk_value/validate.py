from collections import Counter,defaultdict
import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from .config import dump
from .prepare import sha
from .splits import SPLITS
from common.mapping.tomogram import Tomogram


def validate(root):
    root=Path(root);m=json.loads((root/'manifest.json').read_text());seen={s:set() for s in SPLITS};pairs=defaultdict(list)
    bank=json.loads((root/'routes.json').read_text());tomo=Tomogram.read(m['map'])
    route_by_id={r['id']:r for r in bank['routes']}
    for route in bank['routes']:
        with np.load(root/route['file']) as cached:
            c=tomo.cost[tuple(cached['astar_cells'].T)]
            assert (np.isfinite(c)&(c>=0)&(c<=15)).all(),f'Native route {route["id"]} above gate'
    total=nonzero=0;directions=vertical=0;unreachable=0;costs=[];distances=[]
    for row in m['windows']:
        path=root/row['file'];assert sha(path)==row['sha256']
        with np.load(path) as d:
            xyz,cost=d['node_xyz'],d['node_cost'];refs=d['query_refs'];f=d['query_fraction']
            physical=(1-f[:,None])*xyz[refs[:,0]]+f[:,None]*xyz[refs[:,1]]
            assert np.allclose(physical,d['query_xyz'],atol=1e-5)
            assert np.isfinite(d['query_xyz']).all() and np.isfinite(xyz).all()
            assert np.isfinite(d['target_cost']).all() and ((d['target_cost']>=0)&(d['target_cost']<=1)).all()
            assert np.isfinite(d['target_distance']).all() and (abs(d['target_distance'])<=1).all()
            assert not np.isnan(d['target_value']).any() and not np.isnan(d['target_approach']).any()
            s,t=d['valid_edges'];weight=d['valid_weight'];n=len(xyz)
            assert ((cost[s]<=.3+1e-7)&(cost[t]<=.3+1e-7)).all()
            assert (abs(xyz[s,2]-xyz[t,2])<=.300001).all()
            assert (np.linalg.norm(xyz[s,:2]-xyz[t,:2],axis=1)>0).all()
            expected=np.linalg.norm(xyz[s]-xyz[t],axis=1)*(1+4*(cost[s]+cost[t])/2)
            assert np.allclose(expected,weight,atol=1e-5)
            graph=csr_matrix((weight,(s,t)),shape=(n,n))
            for i,goal in enumerate(d['goal_nodes']):
                exact=dijkstra(graph.T.tocsr(),indices=int(goal),directed=True) if goal>=0 else np.full(n,np.inf)
                assert np.array_equal(np.isfinite(exact),np.isfinite(d['node_value'][i]))
                assert np.allclose(exact[np.isfinite(exact)],d['node_value'][i,np.isfinite(exact)],atol=1e-4)
                if goal>=0:assert abs(d['goal_xyz'][i,2]-xyz[goal,2])<1e-5
            keys={tuple(v) for v in d['physical_id']}
            assert not any(keys&seen[sp] for sp in SPLITS if sp!=row['split'])
            seen[row['split']].update(keys)
            total+=len(f);nonzero+=int((abs(d['query_xyz'][:,2]-d['start_xyz'][2])>.025).sum())
            directions+=int(d['direction_valid'].sum());vertical+=int(((abs(d['target_direction'][:,2])>.05)&d['direction_valid']).sum())
            unreachable+=int((~np.isfinite(d['target_value'])).sum());costs.extend(d['target_cost'].tolist());distances.extend(d['target_distance'].tolist())
            if row.get('pair_group'):pairs[row['pair_group']].append(row)
    for name,rows in pairs.items():
        assert len(rows)==2,f'Incomplete paired goals: {name}'
        assert rows[0]['split']==rows[1]['split']
        assert np.allclose(rows[0]['start_xyz'],rows[1]['start_xyz'],atol=1e-5)
        goals=[route_by_id[r['source_route']]['body_goal'] for r in rows]
        assert np.allclose(goals[0][:2],goals[1][:2],atol=1e-5)
        assert abs(goals[0][2]-goals[1][2])>.5
        with np.load(root/rows[0]['file']) as a,np.load(root/rows[1]['file']) as b:
            for key in ('node_xyz','node_cost','edge_index','edge_valid','node_distance','node_direction'):
                assert np.array_equal(a[key],b[key]),f'Paired goals change input risk map: {name}/{key}'
    assert sha(Path(m['map']))==m['map_sha256']
    result=dict(windows=len(m['windows']),queries=total,nonzero_delta_z_fraction=nonzero/max(total,1),
                direction_labels=directions,nonzero_vertical_direction_labels=vertical,unreachable_value_labels=unreachable,
                cost_percentiles=np.percentile(costs,[0,25,50,75,100]).tolist(),
                distance_percentiles=np.percentile(distances,[0,25,50,75,100]).tolist(),
                complete_height_groups=len(pairs),physical_overlap_between_splits=0,illegal_edges=0,
                audited_native_routes=len(bank['routes']),same_height_group_risk_input=True,
                map_sha256=m['map_sha256'],manifest_sha256=sha(root/'manifest.json'),model_training_started=False,
                passed=bool(m['complete'] and nonzero/max(total,1)>=.4))
    dump(root/'validation.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))
    if not result['passed']:raise RuntimeError('Dataset has not passed review-readiness checks')
    return result
