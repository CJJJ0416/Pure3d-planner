"""Shared moving-window geometry and differentiable Tiny encoding."""

from itertools import product

import numpy as np

from utils.Traversability.data.encoding_frame import block_frame, prepare_fixed


MODE = "rolling_window"
CORE_SIZE = (6.0, 6.0, 5.0)
HALO = 1.0


def inside(points, lower, upper):
    return ((points >= lower) & (points < upper)).all(1)


def windows(points, seed, training):
    """Anchor each window on a support point, with disjoint scoring ownership."""
    stride = np.asarray(CORE_SIZE) / 2
    cells = np.floor(points / stride).astype(np.int64)
    order = np.lexsort(cells.T[::-1])
    cuts = np.flatnonzero(np.any(cells[order[1:]] != cells[order[:-1]], axis=1)) + 1
    groups = {tuple(cells[rows[0]]): rows for rows in np.split(order, cuts)}
    rng = np.random.default_rng(seed)
    for key, owned in groups.items():
        midpoint = (np.asarray(key) + 0.5) * stride
        anchor = rng.choice(owned) if training else owned[np.argmin(((points[owned] - midpoint) ** 2).sum(1))]
        center = points[anchor].astype(np.float64)
        lower, upper = center - stride, center + stride
        if training:
            neighbours = product(*(range(i - 1, i + 2) for i in key))
            owned = np.concatenate([groups[n] for n in neighbours if n in groups])
            owned = owned[inside(points[owned], lower, upper)]
        yield np.sort(owned), lower


def window_frame(encoder, config, core_lower):
    """Use the lattice alignment of a fixed block at the moving halo bounds."""
    spec = config["encoder"]
    lower = np.asarray(core_lower, dtype=np.float64) - HALO
    frame = block_frame((0, 0, 0), CORE_SIZE, HALO, spec, encoder.cfg.strides)
    width, alignment = frame["world_grid_size_m"], frame["pooling_alignment"]
    frame.update(
        context_lower_m=lower.tolist(),
        context_upper_m=(lower + np.asarray(CORE_SIZE) + 2 * HALO).tolist(),
        integer_origin=((np.floor(lower / width).astype(np.int64) // alignment) * alignment).tolist(),
    )
    return frame


def encode(encoder, points, query_local, config, core_lower, diagnostics=None):
    """Encode all context points once and gather just the requested embeddings."""
    import point_transformer_v3 as ptv3
    import torch

    point, inverse = prepare_fixed(points, window_frame(encoder, config, core_lower))
    if diagnostics is not None:
        diagnostics["tokens"] = len(point.coord)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        feature = ptv3.upcast(encoder(point)).feat
    used, back = torch.unique(inverse[query_local], sorted=True, return_inverse=True)
    return feature[used].half(), back
