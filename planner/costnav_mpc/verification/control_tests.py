"""Terminal-zero, derivative and native graph parity regressions."""
import unittest
import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from planner.costnav_mpc.configs.defaults import Config
from planner.costnav_mpc.geometry.fields import GoalField
from planner.costnav_mpc.data.geodesic_teacher import NativeGeodesicTeacher
from planner.costnav_mpc.control.mpc import CostMPC,State
from planner.costnav_mpc.models.cost_field import CostField
from common.mapping.tomogram import Tomogram


class FlatField(torch.nn.Module):
    def encode(self,patch): return patch
    def query(self,encoded,query): return query[...,0]*0+1,query[...,0]*0


class FlatScene:
    cost=np.zeros((101,101))
    origin=np.array([-2.,-5.])
    def raw(self,position): return np.zeros(len(position))
    def patch(self,center): return np.zeros((3,65,65),np.float32)


class EuclideanGoal:
    def __init__(self,goal): self.goal=np.asarray(goal)
    def query(self,position):
        delta=np.asarray(position)-self.goal
        length=np.linalg.norm(delta,axis=1)
        return length,delta/np.maximum(length[:,None],1e-6)


class ControlTests(unittest.TestCase):
    def test_frozen_field_keeps_query_gradients(self):
        torch.set_num_threads(1); torch.manual_seed(821111)
        model=CostField().eval().requires_grad_(False)
        with torch.no_grad(): encoded=model.encode(torch.rand(1,3,65,65))
        query=torch.tensor([[[.123,.234,0.]]],requires_grad=True)
        d,c=model.query(encoded,query)
        gradient=torch.autograd.grad((d+c).sum(),query)[0]
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient[...,:2].abs().sum()),0.)
        numerical=[]
        for axis in range(2):
            offset=torch.zeros_like(query); offset[...,axis]=1e-3
            plus=model.query(encoded,query.detach()+offset)
            minus=model.query(encoded,query.detach()-offset)
            numerical.append(float((sum(plus)-sum(minus))/.002))
        np.testing.assert_allclose(gradient.detach().numpy()[0,0,:2],numerical,atol=2e-5)

    def test_stop_then_resume_with_bounded_jerk(self):
        torch.set_num_threads(1)
        cfg=Config()
        controller=CostMPC(FlatField(),FlatScene(),cfg=cfg)
        state=State(np.array([0.,0.,.45]),np.zeros(2),np.zeros(2))
        for goal in (np.array([3.,0.,.45]),np.array([3.,1.,.45])):
            for _ in range(130):
                previous=state
                state,info=controller.solve(state,goal,EuclideanGoal(goal[:2]))
                self.assertAlmostEqual(np.linalg.norm(info['command'][:2]),np.linalg.norm(state.velocity),places=7)
                self.assertAlmostEqual(info['command'][2],state.yaw_rate,places=7)
                self.assertLessEqual(np.linalg.norm(state.velocity),cfg.speed+1e-3)
                self.assertLessEqual(np.linalg.norm(state.acceleration),cfg.acceleration+1e-3)
                self.assertLessEqual(np.linalg.norm(state.acceleration-previous.acceleration)/cfg.dt,cfg.jerk+1e-3)
                if info['status']=='hold':
                    self.assertEqual(np.linalg.norm(state.velocity),0.)
                    self.assertEqual(state.yaw_rate,0.)
                    self.assertLessEqual(np.linalg.norm(state.position[:2]-goal[:2]),cfg.position_tolerance)
                    break
            else: self.fail('Goal did not settle to exact zero')

    def test_interpolated_goal_gradient(self):
        x,y=np.indices((20,20))
        field=GoalField(.3*x+.4*y,np.array([-1.,-1.]),.1,np.zeros(3),0.)
        value,gradient=field.query([[.12,.23]])
        np.testing.assert_allclose(gradient,[[3.,4.]])

    def test_exported_graph_matches_native_search(self):
        cost=np.zeros((1,8,9)); cost[0,3,1:7]=50.
        ground=np.zeros_like(cost)
        tomo=Tomogram(cost,ground,np.array([-1.,-1.]),.1)
        teacher=NativeGeodesicTeacher(tomo,.5)
        edges=np.asarray(teacher.astar.export_directed_graph())
        src=np.ravel_multi_index(edges[:,:3].astype(int).T,cost.shape)
        dst=np.ravel_multi_index(edges[:,3:6].astype(int).T,cost.shape)
        graph=coo_matrix((edges[:,6]*.1,(src,dst)),shape=(cost.size,cost.size)).tocsr()
        for start,goal in (([0,1,1],[0,6,6]),([0,2,7],[0,5,3])):
            result=teacher.query(tomo.xyz([start])[0]+[0,0,.4],tomo.xyz([goal])[0]+[0,0,.4])
            self.assertTrue(result['label_valid']); self.assertTrue(result['reachable'])
            expected=dijkstra(graph,indices=np.ravel_multi_index(start,cost.shape))[np.ravel_multi_index(goal,cost.shape)]
            self.assertAlmostEqual(result['distance_m'],expected,places=6)


if __name__=='__main__': unittest.main()
