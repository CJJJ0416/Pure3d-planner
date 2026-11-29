"""Query the learned signed risk distance on observed support nodes."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .tomogram import SupportGraph

CHECKPOINT_TYPE = "cost_mpc_static_field_v1"
PATCH_EXTENT_M = 3.2
PATCH_RESOLUTION_M = 0.1
PATCH_AXIS_M = np.arange(-32, 33) * PATCH_RESOLUTION_M
FOOTPRINT_RADIUS_M = 0.15


def _conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.SiLU(),
    )


class _TerrainEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = _conv(3, 16)
        self.enc2 = _conv(16, 32)
        self.enc3 = _conv(32, 64)
        self.dec2 = _conv(96, 32)
        self.dec1 = _conv(48, 32)

    def forward(self, patch):
        """风险距离网络前向：输出局部风险与距离特征。"""
        fine = self.enc1(patch)
        middle = self.enc2(F.avg_pool2d(fine, 2))
        coarse = self.enc3(F.avg_pool2d(middle, 2))
        up = F.interpolate(coarse, size=middle.shape[-2:], mode="bilinear", align_corners=True)
        decoded = self.dec2(torch.cat((middle, up), dim=1))
        up = F.interpolate(decoded, size=fine.shape[-2:], mode="bilinear", align_corners=True)
        return self.dec1(torch.cat((fine, up), dim=1))


class RiskDistanceField(nn.Module):
    """地形风险/距离联合预测网络及权重加载。"""

    def __init__(self):
        super().__init__()
        self.encoder = _TerrainEncoder()
        self.static = nn.Sequential(
            nn.Linear(36, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1)
        )

    @classmethod
    def from_checkpoint(cls, path, device="cpu"):
        """Load the frozen checkpoint's signed-distance output row."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("type") != CHECKPOINT_TYPE:
            raise ValueError(f"Expected a {CHECKPOINT_TYPE} checkpoint")
        state = dict(checkpoint["model"])
        state["static.4.weight"] = state["static.4.weight"][:1]
        state["static.4.bias"] = state["static.4.bias"][:1]
        field = cls()
        field.load_state_dict(state)
        return field.to(device).eval().requires_grad_(False)

    def _distance(self, encoded, relative_xyz):
        # Patch axes are (x, y); grid_sample expects (column, row).
        xyz = relative_xyz / PATCH_EXTENT_M
        grid = xyz[..., [1, 0]].unsqueeze(2)
        samples = (
            F.grid_sample(encoded, grid, mode="bilinear", padding_mode="border", align_corners=True)
            .squeeze(-1)
            .transpose(1, 2)
        )
        radius = torch.full_like(xyz[..., :1], FOOTPRINT_RADIUS_M)
        return self.static(torch.cat((samples, xyz, radius), dim=-1)).squeeze(-1).tanh()

    def query_support(
        self, graph: SupportGraph, body_xyz, *, body_height: float, context_xy=None
    ) -> np.ndarray:
        """Return one signed distance in metres per graph node, in node order."""
        return self.query_cells(graph.tomo, graph.cells, body_xyz, body_height=body_height, context_xy=context_xy)

    @torch.inference_mode()
    def query_cells(self, tomo, cells, body_xyz, *, body_height: float, context_xy=None):
        """Query the admitted cells in their supplied order, without graph edges.

        The checkpoint uses a 6.4 m XY patch and a fixed 0.15 m footprint
        radius. Encode each queried slice separately using observed cost,
        relative body height and a validity mask. Query coordinates use the
        node's actual support height plus the supplied body offset. Repeated
        representations of the same XYZ share a prediction from the lowest
        slice in which that observed surface appears.
        """
        body = np.asarray(body_xyz, dtype=float)
        if body.shape != (3,) or not np.isfinite(body).all():
            raise ValueError("Expected a finite body XYZ")
        if not np.isfinite(body_height) or body_height < 0:
            raise ValueError("Expected a finite, nonnegative body height")

        center = body[:2] if context_xy is None else np.asarray(context_xy, dtype=float)
        if center.shape != (2,) or not np.isfinite(center).all():
            raise ValueError("Expected a finite CostField context center XY")
        center_xy = tomo.origin + np.rint((center - tomo.origin) / tomo.resolution) * tomo.resolution
        if not len(cells):
            return np.empty(0, dtype=np.float32)
        xyz, first_node, node_index = np.unique(tomo.xyz(cells), axis=0, return_index=True, return_inverse=True)
        relative = xyz + [0.0, 0.0, body_height] - [*center_xy, body[2]]
        if (abs(relative[:, :2]) > PATCH_EXTENT_M + 1e-5).any():
            raise ValueError("Support nodes exceed the CostField XY patch")

        layer_ids, layer_index = np.unique(cells[first_node, 0], return_inverse=True)
        xy = np.rint((center_xy[:, None] + PATCH_AXIS_M - tomo.origin[:, None]) / tomo.resolution).astype(int)
        nx, ny = tomo.ground.shape[1:]
        ix, iy = xy
        inside = ((ix >= 0) & (ix < nx))[:, None] & ((iy >= 0) & (iy < ny))[None, :]
        index = (
            layer_ids[:, None, None],
            ix.clip(0, nx - 1)[None, :, None],
            iy.clip(0, ny - 1)[None, None, :],
        )
        z = tomo.ground[index]
        cost = tomo.feature_cost[index]
        valid = inside & np.isfinite(z) & np.isfinite(cost) & (cost >= 0) & (cost <= 1)
        patches = np.stack(
            (np.where(valid, cost, 1.0), np.where(valid, z + body_height - body[2], 0.0), valid), axis=1
        )
        weight = self.static[0].weight
        encoded = self.encoder(torch.as_tensor(patches, device=weight.device, dtype=weight.dtype))
        query = torch.as_tensor(relative, device=weight.device, dtype=weight.dtype)
        distance = torch.empty(len(relative), device=weight.device, dtype=weight.dtype)
        for index in range(len(layer_ids)):
            nodes = np.flatnonzero(layer_index == index)
            ids = torch.as_tensor(nodes, device=weight.device)
            distance[ids] = self._distance(encoded[index : index + 1], query[ids][None])[0]
        return distance.cpu().numpy()[node_index.ravel()]
