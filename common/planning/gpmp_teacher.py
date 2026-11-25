"""Native VST GPMP teacher adapter. No local planner is imported."""
import sys
import numpy as np

class GPMPEngine:
    def __init__(self, payload, block, native_dir):
        sys.path.insert(0, str(native_dir))
        import a_star  # Register the native planner types before importing the wrapper.
        import traj_opt
        import ele_planner

        fields = np.asarray(payload['data'][(slice(None),) + block], dtype=np.float64)
        cost, gx, gy, ground, ceiling = fields
        valid = np.isfinite(ground)
        cost[~valid] = 50.
        ceiling = np.nan_to_num(ceiling, nan=1e6)
        shared = valid[1:] & valid[:-1] & (np.abs(np.diff(ground, axis=0)) < .1)
        gateway = np.zeros_like(cost, dtype=np.int32)
        change = np.diff(cost, axis=0)
        gateway[:-1][shared & (change < -8)] = 2
        gateway[1:][shared & (change > 8)] = -2

        def flat(values):
            return np.ascontiguousarray(values.reshape(-1, values.shape[-1]))

        self.engine = ele_planner.OfflineElePlanner(max_heading_rate=10., use_quintic=True)
        self.engine.init_map(15., 15., float(payload['resolution']), len(cost), 1.,
                             *(flat(arr) for arr in (cost, ground, ceiling, gateway, gy, -gx)))

    def route(self, start, goal):
        if not self.engine.plan(start[[0, 2, 1]], goal[[0, 2, 1]], True):
            return None, None
        optimizer = self.engine.get_trajectory_optimizer_wnoj()
        raw = np.asarray(optimizer.get_result_matrix())
        layers = np.rint(np.asarray(optimizer.get_layers()).ravel()).astype(int)
        height = np.asarray(optimizer.get_heights()).ravel()
        if len(raw) < 2 or len(raw) != len(height) or len(height) != len(layers):
            return None, None
        # Native trajectory stores grid y before grid x. Heights are in metres.
        return np.c_[raw[:, raw.shape[1] // 2], raw[:, 0], height], layers
