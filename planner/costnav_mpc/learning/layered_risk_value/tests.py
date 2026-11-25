"""Physical layer, batch independence, branch grouping and finite loss checks."""
import unittest
import numpy as np
import torch
from scipy.sparse import csr_matrix
from common.mapping.tomogram import Tomogram
from planner.costnav_mpc.learning.physical_field.geometry import build
from planner.costnav_mpc.learning.physical_field.labels import risk,values
from .data import derive
from .model import LayeredRiskValue,SupportRef
from .runtime import predictions
from .loss import compute
from .search import guided


def example():
    z=np.stack((np.zeros((20,16)),np.full((20,16),2.)))
    cost=np.zeros_like(z);cost[:,16:]=40.
    graph=build(Tomogram(cost,z,np.zeros(2),.1));labels=risk(graph)
    start=graph.match([.1,.5,.32]);goals=np.array([graph.match([.7,.5,.32]),graph.match([1.2,.5,.32]),graph.match([.7,.5,2.32])])
    rem,approach=values(graph,start,goals);edge=graph.geometry.tocoo();rng=np.random.default_rng(821111)
    ids=rng.choice(len(graph.xyz),256,replace=False)
    raw=dict(node_xyz=graph.xyz,node_cost=graph.cost,edge_index=np.vstack((edge.row,edge.col)),
             edge_valid=(np.asarray(graph.valid[edge.row,edge.col]).reshape(-1)>0).astype(np.float32),
             start_xyz=graph.xyz[start],start_node=np.array(start,np.int32),goal_xyz=graph.xyz[goals],goal_nodes=goals,
             node_value=rem,node_approach=approach,valid_edges=np.vstack((graph.source,graph.target)),
             valid_weight=graph.valid[graph.source,graph.target].A1.astype(np.float32),
             query_xyz=graph.xyz[ids],query_refs=np.stack((ids,ids),-1).astype(np.int32),query_fraction=np.zeros(256,np.float32),
             target_cost=labels['cost'][ids],target_distance=labels['distance'][ids],
             target_direction=labels['direction'][ids],direction_valid=labels['direction_valid'][ids])
    extra,_=derive(raw,rng);raw.update(extra)
    return {k:torch.from_numpy(np.array(v,copy=True)) for k,v in raw.items()}


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1);torch.manual_seed(821111)

    def test_explicit_pairs_and_equal_optimal_branches(self):
        d=example()
        for stage in range(3):
            pairs=d['branch_pairs'][stage,d['branch_pair_valid'][stage]]
            for a,b in pairs.tolist():
                self.assertEqual(int(d['candidate_group'][a]),int(d['candidate_group'][b]))
                qa=d['candidate_prefix'][a]+d['candidate_value'][stage,a];qb=d['candidate_prefix'][b]+d['candidate_value'][stage,b]
                self.assertGreater(abs(float(qa-qb)),.05)
        self.assertFalse(bool(torch.isfinite(d['candidate_value'][2,d['candidate_valid']]).any()))

    def test_batch_maps_do_not_exchange_messages(self):
        d=example();model=LayeredRiskValue().eval()
        with torch.no_grad():
            one=model.encode_many([d])[0];two=model.encode_many([d,d])
        torch.testing.assert_close(one['h'],two[0]['h'],atol=2e-5,rtol=2e-5)
        torch.testing.assert_close(two[0]['h'],two[1]['h'],atol=2e-5,rtol=2e-5)

    def test_disconnected_goal_has_finite_loss_and_gradients(self):
        d=example();model=LayeredRiskValue();encoded=model.encode_many([d])[0]
        outputs=predictions(model,encoded,d,2);loss,_=compute(*outputs,d,2);loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertTrue(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()))

    def test_wrong_goal_floor_reference_rejected(self):
        d=example();model=LayeredRiskValue().eval();e=model.encode_many([d])[0]
        node=d['goal_nodes'][0:1].long();ref=SupportRef(torch.stack((node,node),-1),torch.zeros(1))
        with self.assertRaises(ValueError):model.query_value(e,d['goal_xyz'][0:1],ref,d['goal_xyz'][2],ref)

    def test_search_backtracks_and_never_calls_start_a_solution(self):
        graph=csr_matrix(([1.,1.,1.,1.],([0,0,1,2],[1,2,3,4])),shape=(5,5))
        path,status=guided(graph,0,4,np.array([0.,0.,10.,0.,0.]),budget=20)
        self.assertTrue(status['reached']);self.assertEqual(path.tolist(),[0,2,4])
        _,status=guided(graph,0,4,np.zeros(5),budget=1);self.assertFalse(status['reached'])


if __name__=='__main__':unittest.main()
