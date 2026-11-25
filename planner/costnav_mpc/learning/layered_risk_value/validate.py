"""Independent validation of actual branch chains, pairs and physical identity."""
import json
from pathlib import Path
import numpy as np
from planner.costnav_mpc.learning.physical_field.prepare import sha
from planner.costnav_mpc.learning.physical_field.config import dump
from .data import graph_of
from . import DATA_TYPE


def validate(root):
    root=Path(root);m=json.loads((root/'manifest.json').read_text());source=Path(m['source_manifest']).parent
    assert m['type']==DATA_TYPE and m['complete']
    assert sha(source/'manifest.json')==m['source_manifest_sha256']
    queries=z_queries=decision_z=decisions=total_pairs=hard=0;groups={}
    for row in m['windows']:
        assert sha(source/row['file'])==row['sha256'];assert sha(root/row['label_file'])==row['label_sha256']
        with np.load(source/row['file']) as saved:raw={key:saved[key] for key in saved.files}
        with np.load(root/row['label_file']) as saved:d={key:saved[key] for key in saved.files}
        xyz=raw['node_xyz'];g=graph_of(raw);refs=d['risk_refs'];f=d['risk_fraction']
        assert np.allclose((1-f[:,None])*xyz[refs[:,0]]+f[:,None]*xyz[refs[:,1]],d['risk_xyz'],atol=1e-5)
        edges=raw['edge_index'];keys=np.sort(edges[0]*len(xyz)+edges[1]);qkeys=refs[:,0]*len(xyz)+refs[:,1]
        positions=np.searchsorted(keys,qkeys).clip(max=len(keys)-1)
        assert ((refs[:,0]==refs[:,1])|(keys[positions]==qkeys)).all()
        assert np.array_equal(d['goal_visible'],raw['goal_nodes']>=0)
        assert np.array_equal(d['goal_refs'],np.repeat(raw['goal_nodes'][:,None],2,axis=1))
        assert len(np.unique(d['token_ids']))==len(d['token_ids']) and len(d['token_ids'])<=128
        valid=d['candidate_valid'];ids=d['candidate_nodes'];assert (raw['node_cost'][ids[valid]]<=.300001).all()
        assert np.array_equal(np.isfinite(d['candidate_value'][:,valid]),np.isfinite(raw['node_value'][:,ids[valid]]))
        assert np.allclose(d['candidate_value'][:,valid],raw['node_value'][:,ids[valid]],atol=1e-4)
        for group,node in enumerate(d['decision_nodes']):
            chain=d['prefix_path_nodes'][d['prefix_path_offsets'][group]:d['prefix_path_offsets'][group+1]]
            assert chain[0]==raw['start_node'] and chain[-1]==node and len(np.unique(chain))==len(chain)
            cost=0.
            for a,b in zip(chain[:-1],chain[1:]):assert g[a,b]>0;cost+=g[a,b]
            for k in np.flatnonzero(d['candidate_group']==group):
                assert ids[k] not in chain and g[node,ids[k]]>0
                assert abs(cost+g[node,ids[k]]-d['candidate_prefix'][k])<1e-4
        for stage in range(3):
            pairs=d['branch_pairs'][stage,d['branch_pair_valid'][stage]];total_pairs+=len(pairs)
            hard+=int(d['branch_pair_hard'][stage].sum())
            if len(pairs):
                a,b=pairs.T;assert (d['candidate_group'][a]==d['candidate_group'][b]).all()
                q=d['candidate_prefix']+d['candidate_value'][stage]
                assert (np.isfinite(q[a])&np.isfinite(q[b])&(abs(q[a]-q[b])>.05)).all()
        if row.get('pair_group'):groups.setdefault(row['pair_group'],[]).append(row)
        risk_z=int((abs(d['risk_xyz'][:,2]-raw['start_xyz'][2])>.025).sum())
        dec_z=int(((abs(xyz[ids,2]-raw['start_xyz'][2])>.025)&valid).sum())
        queries+=len(f)+int(valid.sum());z_queries+=risk_z+dec_z;decision_z+=dec_z;decisions+=int(valid.sum())
    for name,rows in groups.items():
        assert len(rows)==2 and rows[0]['split']==rows[1]['split'],name
    result=dict(passed=z_queries/max(queries,1)>=.4,manifest_sha256=sha(root/'manifest.json'),
                source_manifest_sha256=m['source_manifest_sha256'],windows=len(m['windows']),queries=queries,
                nonzero_delta_z_fraction=z_queries/max(queries,1),decision_queries=decisions,
                decision_nonzero_delta_z_fraction=decision_z/max(decisions,1),branch_pairs=total_pairs,hard_branch_pairs=hard,
                height_goal_groups=len(groups),illegal_branch_edges=0,training_started=False)
    dump(root/'validation.json',result);print(json.dumps(result,indent=2),flush=True)
    if not result['passed']:raise ValueError('Nonzero real Z query fraction below 40%')
    return result
