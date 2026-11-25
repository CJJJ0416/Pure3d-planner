"""Verify VST height matching semantics without importing its ROS/native wrapper."""
import ast
from common.paths import ROOT
from contextlib import redirect_stdout
import io
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from common.mapping.tomogram import Tomogram
from planner.costnav_mpc.data.geodesic_teacher import LayerMatcher


class HeightMatchTests(unittest.TestCase):
    def test_same_xy_different_physical_heights(self):
        tomo=Tomogram(np.array([[[0.]],[[4.]]]),np.array([[[0.]],[[2.7]]]),np.array([-.2,-.3]),.1)
        matcher=LayerMatcher(tomo,.5)
        self.assertEqual(matcher.match_best_layer(-.2,-.3,0.),0)
        self.assertEqual(matcher.match_best_layer(-.2,-.3,2.7),1)
        self.assertIsNone(matcher.match_best_layer(-.2,-.3,1.3))
        self.assertIsNone(matcher.match_best_layer(100.,-.3,0.))

    def test_cost_then_height_matches_original_vst(self):
        source=ROOT/'third_party_lib/vst_global_planner/planner/planner_wrapper.py'
        tree=ast.parse(source.read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='TomogramPlanner')
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='match_best_layer')
        namespace={'np':np}
        exec(compile(ast.Module(body=[method],type_ignores=[]),str(source),'exec'),namespace)
        rng=np.random.default_rng(821111)
        ground=rng.uniform(-1.,3.,(6,3,4))
        cost=rng.uniform(0.,50.,ground.shape)
        cost[0]=0.
        ground[1,1,1]=np.nan
        tomo=Tomogram(cost,ground,np.array([-.2,-.3]),.1)
        matcher=LayerMatcher(tomo,.5)
        fields=np.zeros((5,*ground.shape)); fields[0]=cost
        original=SimpleNamespace(_grid_cell_by_xy=matcher._grid_cell_by_xy,n_slice=6,
            layer_elev_grids=ground,valid_ground=np.isfinite(ground),tomogram=fields,
            slice_dh=.5,cost_threshold=15.)
        with redirect_stdout(io.StringIO()):
            for _ in range(100):
                x,y=rng.integers([0,0],[3,4]); p=tomo.origin+np.array([x,y])*.1
                height=float(rng.uniform(-1.,3.))
                expected=namespace['match_best_layer'](original,*p,height)
                self.assertEqual(matcher.match_best_layer(*p,height),expected)


if __name__=='__main__':
    unittest.main()
