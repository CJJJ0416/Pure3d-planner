from dataclasses import asdict, dataclass
import json
from pathlib import Path

from common.paths import ROOT


@dataclass(frozen=True)
class Config:
    seed: int = 821111
    width: float = 6.4
    height: float = 5.0
    body_height: float = .32
    cost_limit: float = 15.
    cost_scale: float = 50.
    max_step: float = .3
    merge_height: float = .025
    distance_limit: float = 1.
    queries: int = 256
    query_xy_extent: float = 1.8
    query_z_extent: float = 1.5
    horizon_distances: tuple = (.75, 1.5, 3.)
    hidden: int = 64
    tokens: int = 128
    heads: int = 4
    attention_layers: int = 2

    def record(self):
        return asdict(self)


DEFAULT_MAP = ROOT / "datasets/simulation/terrain_gentle_20261124/global_reference/vst_nominal.pickle"
DEFAULT_SCENE = DEFAULT_MAP.parent.parent / "scene/scene.json"


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
