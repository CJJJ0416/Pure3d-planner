"""Python 3.10 native VST/GPMP worker for genuinely long flat/detour queries."""
import argparse
from collections import Counter
import json
from pathlib import Path
import pickle

import numpy as np

from common.mapping.tomogram import Tomogram
from common.planning.gpmp_teacher import GPMPEngine
from planner.costnav_mpc.learning.physical_field.routes import audit
from planner.costnav_mpc.learning.physical_field.config import Config as GeometryConfig
from .config import Config, save


def generate(map_path, owner_path, output, splits, count=4, attempts=200):
    output = Path(output); output.mkdir(parents=True, exist_ok=True); (output/'routes').mkdir(exist_ok=True)
    if (output/'routes.json').exists():
        return
    tomo = Tomogram.read(map_path); owner = np.load(owner_path)
    with Path(map_path).open('rb') as stream:
        payload = pickle.load(stream)
    rng = np.random.default_rng(Config().seed); rows = []; failures = Counter()
    native = Path('/home/cjh/glocal-nav2/install/global_planner/lib/global_planner/native')
    for split in splits:
        value = ('train', 'validation', 'test').index(split)
        cells = np.argwhere(tomo.admitted & (owner == value)); positions = tomo.xyz(cells)
        # Use floor-like starts. Long queries remain native A*/GPMP queries.
        floor = (np.abs(positions[:, 2] % .1) < .015) | (np.abs(positions[:, 2] % .1-.1) < .015)
        if floor.any():
            cells, positions = cells[floor], positions[floor]
        totals = Counter()
        for attempt in range(attempts):
            start_at = int(rng.integers(len(cells))); start = cells[start_at]; p = positions[start_at]
            d = positions-p; distance = np.linalg.norm(d[:, :2], axis=1)
            choices = np.flatnonzero((distance >= 8.) & (distance <= 16.) & (abs(d[:, 2]) <= .08))
            if not len(choices):
                continue
            goal = cells[int(rng.choice(choices))]
            low = np.maximum(np.minimum(start[1:], goal[1:])-20, 0)
            high = np.minimum(np.maximum(start[1:], goal[1:])+21, tomo.cost.shape[1:])
            block = (slice(None), slice(low[0], high[0]), slice(low[1], high[1]))
            field = payload['data'][(slice(None),)+block].copy(); allowed = owner[block] == value
            field[0][~allowed] = 50.; field[3][~allowed] = np.nan
            local = Tomogram(field[0], field[3], tomo.origin+low*tomo.resolution, tomo.resolution)
            engine = GPMPEngine(dict(payload, data=field), (slice(None),)*3, native, body_height=.32)
            a, b = start-[0, *low], goal-[0, *low]
            points, layers = engine.route(a, b)
            data, reason = audit(points, layers, local, a, b, GeometryConfig())
            if reason:
                failures[reason] += 1; continue
            suffix = np.asarray(engine.engine.get_debug_path(), np.int32).reshape(-1, 3)
            chain = np.vstack((a, suffix)); costs = local.cost[tuple(chain.T)]
            if not np.all(np.isfinite(costs) & (costs >= 0) & (costs <= 15.)):
                failures['native_path_above_gate'] += 1; continue
            length = float(np.linalg.norm(np.diff(data['gpmp_xyz'], axis=0), axis=1).sum())
            chord = np.linalg.norm(data['body_goal'][:2]-data['body_start'][:2])
            kind = 'detour' if length > 1.15*chord else 'flat'
            if np.ptp(data['physical_xyz'][:, 2]) > .12 or totals[kind] >= count:
                continue
            chain[:, 1:] += low; file = f'routes/route_{len(rows):04d}.npz'
            np.savez_compressed(output/file, **data, astar_cells=chain)
            rows.append(dict(id=len(rows), file=file, split=split, kind=kind, connector=None, pair_group=None,
                             body_start=data['body_start'].tolist(), body_goal=data['body_goal'].tolist(), length_m=length))
            totals[kind] += 1
            save(output/'progress.json', dict(routes=rows, failures=dict(failures)))
            if min(totals['flat'], totals['detour']) >= count:
                break
        print(json.dumps(dict(split=split, routes=dict(totals))), flush=True)
    save(output/'routes.json', dict(routes=rows, failures=dict(failures), complete=True,
         route_source='native VST A* then GPMP, one body-height offset .32m', map=str(Path(map_path).resolve())))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--map', type=Path, required=True); p.add_argument('--owner', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True); p.add_argument('--splits', nargs='+', required=True)
    p.add_argument('--count', type=int, default=4); p.add_argument('--attempts', type=int, default=200)
    args = p.parse_args(); generate(args.map, args.owner, args.output, args.splits, args.count, args.attempts)
