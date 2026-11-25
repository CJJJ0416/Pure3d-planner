"""Build the small ROS C++ runtime only when its sources change.

Usage: source Entrance/shell/_internal/sim_env.bash; python3 -m planner.mppi_planner.plan_manage.native_runtime
"""
import hashlib
import json
from pathlib import Path
import subprocess
from common.paths import ROOT


def binaries():
    source=ROOT/'planner/mppi_planner'
    build=ROOT/'.cache/mppi_runtime_build'
    inputs=[source/'CMakeLists.txt',source/'package.xml',
        *sorted((source/'plan_manage/src').glob('*.cpp')),
        *sorted((source/'visualization').rglob('*.cpp')),
        *sorted((source/'visualization').rglob('*.hpp')),
        *sorted((source/'traj_utils').rglob('*.hpp')),
        *sorted((source/'traj_utils/src').glob('*.cpp'))]
    digest=hashlib.sha256(b''.join(p.read_bytes() for p in inputs)).hexdigest()
    targets={name:build/name for name in ['mppi_trajectory_server','mppi_visualization_node','mppi_execution_check']}
    marker=build/'source.sha256'
    if not marker.exists() or marker.read_text().strip()!=digest or not all(p.is_file() for p in targets.values()):
        build.mkdir(parents=True,exist_ok=True)
        with (build/'build.log').open('w') as log:
            subprocess.run(['cmake','-S',str(source),'-B',str(build),'-DCMAKE_BUILD_TYPE=Release',
                '-DPython3_EXECUTABLE=/usr/bin/python3','-DPYTHON_EXECUTABLE=/usr/bin/python3'],stdout=log,stderr=subprocess.STDOUT,check=True)
            subprocess.run(['cmake','--build',str(build),'-j','3'],stdout=log,stderr=subprocess.STDOUT,check=True)
        marker.write_text(digest+'\n')
    return targets


if __name__=='__main__':
    print(json.dumps({k:str(v) for k,v in binaries().items()},indent=2))
