"""Exact spatial KNN in the persistent cost worker."""
from functools import lru_cache
from pathlib import Path
import time

import numpy as np


_GRID_WIDTH = 0.25
_MAX_GRID_CELLS = 8_000_000


class GridTooLarge(ValueError):
    """The dense spatial index would exceed its size or coordinate limits."""


@lru_cache(maxsize=8)
def _kernels(count, device):
    import cupy as cp

    source = Path(__file__).with_name('knn_grid.cu').read_text()
    module = cp.RawModule(code=f'#define KNN_COUNT {count}\n{source}',
                          options=('--std=c++11', '--fmad=false'))
    return module.get_function('query'), module.get_function('ranges')


def cuda_statistics(xyz, options, device):
    import cupy as cp

    started = time.perf_counter()
    count = min(max(options.k, options.min_other_neighbors), len(xyz) - 1)
    mean_count = min(options.k, count)
    if count > 64:
        raise GridTooLarge('CUDA KNN supports up to 64 neighbors')
    if np.max(np.abs(xyz)) / _GRID_WIDTH >= np.iinfo(np.int32).max - 2:
        raise GridTooLarge('Context exceeds CUDA grid coordinate range')

    with cp.cuda.Device(device):
        sync = cp.cuda.get_current_stream().synchronize
        input_xyz = cp.asarray(xyz)
        sync()
        uploaded = time.perf_counter()

        query, ranges = _kernels(count, device)
        points = input_xyz.astype(cp.float64, copy=False)
        cells = cp.floor(points / _GRID_WIDTH).astype(cp.int32)
        origin = cells.min(axis=0).get()
        dims = cells.max(axis=0).get().astype(np.int64) - origin + 1
        if any(int(d) > _MAX_GRID_CELLS for d in dims):
            raise GridTooLarge(f'CUDA KNN grid dimensions exceed limit: {dims.tolist()}')
        grid_size = int(np.prod(dims))
        if grid_size > _MAX_GRID_CELLS:
            raise GridTooLarge(f'CUDA KNN grid exceeds {_MAX_GRID_CELLS} cells: {grid_size}')
        dims = dims.astype(np.int32)
        cells -= cp.asarray(origin)
        nx, ny, nz = dims
        keys = (cells[:, 0] * ny + cells[:, 1]) * nz + cells[:, 2]
        order = cp.argsort(keys).astype(cp.int64, copy=False)
        first, last = (cp.zeros(grid_size, dtype=cp.int32) for _ in range(2))
        block = (128,)
        grid = ((len(xyz) + block[0] - 1) // block[0],)
        point_count = np.int32(len(xyz))
        ranges(grid, block, (keys, order, point_count, first, last))
        distances = cp.empty((len(xyz), count), dtype=cp.float64)
        sync()
        indexed = time.perf_counter()

        query(grid, block, (points, order, first, last, point_count, *origin, *dims,
                            np.float64(_GRID_WIDTH), distances))
        sync()
        queried = time.perf_counter()

        mean = distances[:, :mean_count].mean(axis=1)
        mu, sigma = mean.mean(), mean.std()
        threshold = mu + options.alpha * sigma
        sparse = (distances[:, options.min_other_neighbors - 1] > options.small_radius
                  if count >= options.min_other_neighbors else True)
        keep = ~((mean > threshold) & sparse)
        sync()
        reduced = time.perf_counter()
        host_keep = keep.get()
        host_mean, host_std, host_threshold = cp.stack([mu, sigma, threshold]).get()
        done = time.perf_counter()

    return host_keep, dict(backend='cuda', mean=float(host_mean), std=float(host_std),
        threshold_m=float(host_threshold), timing=dict(input_upload_s=uploaded-started,
            index_s=indexed-uploaded, knn_s=queried-indexed, decision_s=reduced-queried,
            mask_download_s=done-reduced, total_s=done-started))
