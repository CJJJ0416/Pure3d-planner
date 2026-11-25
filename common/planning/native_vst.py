"""Frame/height adapter for the original flight-type-3 VST Python package.

Search, layer matching, gateways and GPMP stay in pct_planning.TomogramPlanner.
The scene's original map coordinates are world here, separate from the LIO map.
"""
from contextlib import contextmanager
import ctypes
import os
from pathlib import Path
import sys

import numpy as np


@contextmanager
def native_log(path):
    sys.stdout.flush()
    with Path(path).open('w') as stream:
        original = os.dup(1)
        try:
            os.dup2(stream.fileno(), 1)
            yield
        finally:
            sys.stdout.flush()
            ctypes.CDLL(None).fflush(None)
            os.dup2(original, 1)
            os.close(original)


class NativeVST:
    def __init__(self, tomogram, native_dir, body_height=.32):
        # Load just this installed package, without sourcing another robot overlay.
        prefix = Path(native_dir).resolve().parents[2]
        packages = prefix/'local/lib/python3.10/dist-packages'
        if not packages.is_dir():
            raise FileNotFoundError(f'Native VST Python package missing: {packages}')
        sys.path.insert(0, str(packages))
        os.environ['AMENT_PREFIX_PATH'] = str(prefix)+os.pathsep+os.environ.get('AMENT_PREFIX_PATH', '')
        from pct_planning.config import Config
        from pct_planning.planner_wrapper import TomogramPlanner
        config = Config()
        # Keep the approved VST cost gate. All adjacency/optimization is native.
        config.planner.cost_threshold = 15.
        self.planner = TomogramPlanner(config)
        self.planner.loadTomogram(tomogram)
        self.planner.planner.set_reference_height(body_height)
        self.body_height = float(body_height)
        self.source = sys.modules[TomogramPlanner.__module__].__file__

    def route(self, body_start, body_goal):
        # Native match_best_layer queries terrain elevation, not body elevation.
        start, goal = np.array(body_start, dtype=float), np.array(body_goal, dtype=float)
        start[2] -= self.body_height
        goal[2] -= self.body_height
        xyz = self.planner.plan(start, goal)
        if xyz is None:
            return None, None, None
        xyz = np.array(xyz, dtype=float, copy=True)
        # transTrajGrid2Map has an original +0.5m RViz lift. The native optimizer
        # already applies body_height, so remove that display lift exactly once.
        xyz[:, 2] -= .5
        optimizer = self.planner.planner.get_trajectory_optimizer_wnoj()
        layers = np.rint(optimizer.get_layers()).astype(np.int32).ravel()
        # Native result matrix is (slice, ix, iy), despite input (slice, iy, ix).
        cells = np.asarray(self.planner.planner.get_path_finder().get_result_matrix(), dtype=np.int32).reshape(-1, 3)
        first = self.planner.start_idx[[0, 2, 1]]
        cells = np.vstack((first, cells))
        astar = np.column_stack((
            self.planner.center+(cells[:, 1:]-self.planner.offset)*self.planner.resolution,
            self.planner.layer_elev_grids[tuple(cells.T)]+self.body_height))
        return xyz, layers, astar


def publish_native_map(node, planner, qos, frame='world'):
    """Original MapVisualization merge and layer topics, in scene coordinates."""
    from global_planner.map_visualization import MapVisualization
    from pct_tomography.config.prototype import POINT_FIELDS_XYZI
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import Header

    class SceneMap(MapVisualization):
        def publish(self, topic, points, qos):
            publisher = self.node.create_publisher(PointCloud2, topic, qos)
            valid = np.array(points[np.isfinite(points).all(axis=1)], dtype='<f4', copy=True)
            # Original visualization uses dimension/2, while the native map uses
            # integer dimension//2. Correct the half-cell on odd dimensions only.
            dims = np.array(planner.map_dim)
            valid[:, :2] += (dims*.5-dims//2)*planner.resolution
            header = Header(frame_id=frame, stamp=node.get_clock().now().to_msg())
            publisher.publish(PointCloud2(header=header, height=1, width=len(valid),
                fields=POINT_FIELDS_XYZI, is_bigendian=False, point_step=16,
                row_step=valid.nbytes, is_dense=True, data=valid.tobytes()))
            self.publishers.append(publisher)
            self.counts[topic] = len(valid)

        def __init__(self):
            self.counts = {}
            super().__init__(node, planner, qos)

    return SceneMap()
