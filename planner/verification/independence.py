"""Run with the numerical Python environment, no simulator or training needed."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

from common.paths import ROOT

PLANNERS = ('mppi_planner', 'costnav_mpc', 'light_planner')

ISOLATED = r'''
import importlib, importlib.abc, json, sys
from pathlib import Path
import numpy as np
import torch
owner = sys.argv[1]
class Boundary(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        forbidden = ['planner.'+name for name in ('mppi_planner','costnav_mpc','light_planner') if name != owner]
        forbidden += ['planner.neupan','planner.learning_planner']
        if any(fullname == p or fullname.startswith(p+'.') for p in forbidden):
            raise AssertionError('Forbidden planner dependency: '+fullname)
sys.meta_path.insert(0, Boundary())
torch.set_num_threads(1)
# ROS adapters must use the system ROS Python, rather than this Torch Python.
ros_only = {'planner.mppi_planner.scripts.check_runtime_ros',
            'planner.mppi_planner.scripts.profile_publication',
            'planner.light_planner.interactive','planner.light_planner.visualization.rviz'}
count = 0
for p in sorted((Path('planner')/owner).rglob('*.py')):
    if p.name == '__main__.py' or p.name.startswith('test') or any(s in p.parts for s in ('test','verification')):
        continue
    module = '.'.join(p.with_suffix('').parts).removesuffix('.__init__')
    if module in ros_only or module == 'planner.costnav_mpc.inference.gazebo':
        continue
    importlib.import_module(module)
    count += 1
if owner == 'mppi_planner':
    from planner.mppi_planner.mppi_opt.controller import CostMPPI,Options
    from planner.mppi_planner.mppi_opt.config import Config
    from planner.mppi_planner.traj_utils.motion_state import State
    from planner.mppi_planner.plan_env.fields import GoalField
    class FlatField(torch.nn.Module):
        def encode(self,patch): return patch
        def query(self,encoded,query): return query[...,0]*0+1,query[...,0]*0
    class FlatScene:
        cost=np.zeros((61,61)); origin=np.array([-3.,-3.]); cfg=Config()
        def raw(self,points): return np.zeros(len(points))
        def patch(self,center): return np.zeros((3,65,65),np.float32)
    scene=FlatScene(); solver=CostMPPI(FlatField(),scene,options=Options(samples=64))
    state=State(np.array([0.,0.,.45]),np.zeros(2),np.zeros(2)); goal=np.array([2.,0.,.45])
    x,y=np.indices(scene.cost.shape)
    field=GoalField(np.hypot(scene.origin[0]+x*.1-goal[0],scene.origin[1]+y*.1-goal[1]),scene.origin,.1,goal,0.)
    next_state,info = solver.solve(state,goal,field)
    assert np.isfinite(info['command']).all() and info['status'] == 'optimized'
    assert np.linalg.norm(next_state.velocity) <= solver.cfg.speed+1e-6
elif owner == 'costnav_mpc':
    class FlatField(torch.nn.Module):
        def encode(self,patch): return patch
        def query(self,encoded,query): return query[...,0]*0+1,query[...,0]*0
    class FlatScene:
        cost=np.zeros((101,101)); origin=np.array([-2.,-5.])
        def raw(self,points): return np.zeros(len(points))
        def patch(self,center): return np.zeros((3,65,65),np.float32)
    class EuclideanGoal:
        def __init__(self,goal): self.goal=np.asarray(goal)
        def query(self,positions):
            delta=np.asarray(positions)-self.goal; length=np.linalg.norm(delta,axis=1)
            return length,delta/np.maximum(length[:,None],1e-6)
    from planner.costnav_mpc.control.mpc import CostMPC,State
    solver = CostMPC(FlatField(),FlatScene())
    state = State(np.array([0.,0.,.45]),np.zeros(2),np.zeros(2))
    _,info = solver.solve(state,np.array([3.,0.,.45]),EuclideanGoal([3.,0.]))
    assert np.isfinite(info['command']).all()
    from planner.costnav_mpc.learning.light_route_distill.model import LightRouteStudent
    from planner.costnav_mpc.learning.light_route_distill.config import Config
    from planner.costnav_mpc.learning.light_route_distill.runtime import RoutePlanner
    from common.mapping.tomogram import Tomogram
    from planner.costnav_mpc.learning.physical_field.geometry import build
    from planner.costnav_mpc.learning.light_route_distill.graph import graph_of
    model = LightRouteStudent().eval()
    checkpoint = Path('runs/planner/light_route_clean600_20261125/train_30epochs/latest.pt')
    if checkpoint.is_file():
        saved = torch.load(checkpoint,map_location='cpu',weights_only=True)
        model = LightRouteStudent(Config(**saved['config'])).eval()
        model.load_state_dict(saved['model'],strict=True)
    physical=build(Tomogram(np.zeros((1,20,16)),np.zeros((1,20,16)),np.zeros(2),.1))
    edge=physical.geometry.tocoo(); start=physical.match([.1,.5,.32]); goal=physical.match([1.2,.5,.32])
    raw=dict(node_xyz=physical.xyz,node_cost=physical.cost,edge_index=np.vstack((edge.row,edge.col)),
             edge_valid=(np.asarray(physical.valid[edge.row,edge.col]).ravel()>0).astype(np.float32),
             start_xyz=physical.xyz[start],start_node=np.array(start),goal_xyz=physical.xyz[goal],
             valid_edges=np.vstack((physical.source,physical.target)),
             valid_weight=np.asarray(physical.valid[physical.source,physical.target]).ravel())
    result = RoutePlanner(model).plan(raw,raw['goal_xyz'],1)
    graph = graph_of(raw)
    assert result.route_nodes and np.isfinite(result.predicted_q).all()
    assert all(graph[a,b] > 0 for path in result.route_nodes for a,b in zip(path[:-1],path[1:]))
else:
    from planner.light_planner import PlannerConfig
    from planner.light_planner.surface import SparseSurfacePlanner
    x,y = np.meshgrid(np.arange(0.,1.01,.1),np.arange(0.,1.01,.1),indexing='ij')
    cloud = np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
    surface = SparseSurfacePlanner(PlannerConfig(cost_threshold=.8,dc_input_cost_max=.8,step_edges=False))
    try:
        surface.load_arrays(cloud,np.full(len(cloud),.1))
        component = np.bincount(surface.component_labels).argmax()
        ids = np.flatnonzero(surface.component_labels == component)
        assert len(ids) > 2
        result = surface.astar(surface.node_xyz[ids[0]],surface.node_xyz[ids[-1]])
        assert result['success'] and np.isfinite(result['xyz']).all()
    finally:
        surface.close()
print(json.dumps(dict(owner=owner,imported_modules=count,isolated_solve=True)))
'''


class Independence(unittest.TestCase):
    def test_no_sibling_module_or_command_references(self):
        for owner in PLANNERS:
            forbidden = ['planner.'+p for p in PLANNERS if p != owner]
            forbidden += ['planner.neupan','planner.learning_planner']
            for path in (ROOT/'planner'/owner).rglob('*.py'):
                tree = ast.parse(path.read_text(),filename=str(path))
                for node in ast.walk(tree):
                    names = [node.module or ''] if isinstance(node,ast.ImportFrom) else (
                        [n.name for n in node.names] if isinstance(node,ast.Import) else (
                        [node.value] if isinstance(node,ast.Constant) and isinstance(node.value,str) else []))
                    for name in names:
                        self.assertFalse(any(name == p or name.startswith(p+'.') for p in forbidden),
                                         f'{path}:{node.lineno}: {name}')

    def test_isolated_imports_and_solves(self):
        for owner in PLANNERS:
            with self.subTest(planner=owner):
                env = dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                           MPLCONFIGDIR='/tmp/pure3d_independence_mpl')
                result = subprocess.run([sys.executable,'-c',ISOLATED,owner],cwd=ROOT,
                                        env=env,text=True,capture_output=True,timeout=90)
                self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)
                print(result.stdout.strip())


if __name__ == '__main__':
    unittest.main()
