"""World-aligned integer lattice for Pure3D cost encoding."""

import math

import numpy as np

PREPROCESSING = "world_grid_v1"


def block_frame(key, size, context, encoder_spec, strides):
    """为编码器构造与块坐标一致的局部坐标系/原点信息。"""
    size = np.asarray(size, dtype=np.float64)
    key = np.asarray(key, dtype=np.int64)
    lower = key * size - context
    scale = float(encoder_spec["scale"])
    grid_size = float(encoder_spec["grid_size"])
    width = grid_size / scale
    alignment = math.prod(strides)
    origin = (np.floor(lower / width).astype(np.int64) // alignment) * alignment
    maximum = int(np.ceil((size + 2 * context) / width).max()) + alignment
    if maximum >= 2**16:
        raise ValueError("Encoding block exceeds the supported 16-bit lattice")
    return dict(
        version=PREPROCESSING,
        block_id=key.tolist(),
        context_lower_m=lower.tolist(),
        context_upper_m=(lower + size + 2 * context).tolist(),
        integer_origin=origin.tolist(),
        world_grid_size_m=width,
        scale=scale,
        grid_size=grid_size,
        pooling_alignment=alignment,
    )


def prepare_fixed(points, frame):
    """Keep the checkpoint's metric features and use a fixed world grid."""
    import torch
    from point_transformer_v3 import Point
    from point_transformer_v3.ops.grid_sample import unique_grid

    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError("Encoding expects a nonempty XYZ context")
    origin = torch.as_tensor(frame["integer_origin"], dtype=torch.long, device=points.device)
    grid = torch.floor(points.double() / frame["world_grid_size_m"]).long() - origin
    if bool((grid < 0).any()) or bool((grid >= 2**16).any()):
        raise ValueError("World grid exceeds its declared encoding block")
    sampled = unique_grid(grid, pick="first", return_inverse=True)
    # Match the checkpoint's scale -> float32 -> CenterShift operation order.
    scaled = (points.double() * frame["scale"]).float()
    lower, upper = scaled.amin(0), scaled.amax(0)
    shift = torch.stack(((lower[0] + upper[0]) * 0.5, (lower[1] + upper[1]) * 0.5, lower[2]))
    coord = scaled[sampled.index] - shift
    zero = torch.zeros_like(coord)
    point = Point(
        coord=coord,
        grid_coord=sampled.grid_coord,
        feat=torch.cat((coord, zero, zero), dim=1),
        offset=torch.tensor([len(coord)], device=points.device),
        grid_size=frame["grid_size"],
    )
    return point, sampled.inverse
