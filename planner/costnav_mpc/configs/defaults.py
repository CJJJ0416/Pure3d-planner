"""Fixed-Z, 3 m stop-at-every-goal experiment settings."""
from dataclasses import asdict,dataclass
import json
from pathlib import Path

from common.paths import ROOT
PARENTS=ROOT/'outputs/planner/vst_long_motion_training_20261121/retimed_dataset'


@dataclass(frozen=True)
class Config:
    seed:int=821111
    resolution:float=.1
    patch_size:int=65
    query_extent:float=1.8
    distance_limit:float=1.
    radius:float=.15
    raw_limit:float=.3
    body_height:float=.4
    waypoint_spacing:float=3.
    dt:float=.1
    horizon:int=20
    speed:float=.8
    acceleration:float=.6
    jerk:float=3.
    yaw_rate:float=1.2
    yaw_acceleration:float=2.
    position_tolerance:float=.5
    arrival_speed_tolerance:float=.05
    dwell:float=.5
    goal_timeout:float=60.


def dump(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
