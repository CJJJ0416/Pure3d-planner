from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

from common.paths import ROOT
DEFAULT_SOURCE = ROOT/'datasets/planner/costnav_mpc_branch_v2_20261125/source_gt'


@dataclass(frozen=True)
class Config:
    seed: int = 821111
    modes: int = 8
    hidden: int = 64
    tokens: int = 128
    heads: int = 4
    max_nodes: int = 64
    max_arc: float = 3.
    segment_arc: float = 1.
    segments: int = 3
    max_segments: int = 64
    width: float = 6.4
    height: float = 5.
    body_height: float = .32
    cost_limit: float = .3
    edge_cost_weight: float = 4.
    goal_tolerance: float = .15
    score_temperature: float = .25
    validation_seed: int = 821112
    local_goal_interval: float = 3.
    local_goal_xy_tolerance: float = .5
    local_goal_z_tolerance: float = .15
    commit_arc: float = .4
    value_queries: int = 66
    hard_fraction: float = .2
    height_fraction: float = .3
    auxiliary_generation_weight: float = .25
    dagger_per_round: int = 512
    dagger_capacity: int = 4200

    def record(self):
        return asdict(self)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)
