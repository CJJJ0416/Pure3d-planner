"""复用 flight type 3 的 TomogramPlanner 和分层显示，全局起点取 odom。

Usage: ros2 launch Entrance/launch/sim/global_path.launch.py
地图缓存：datasets/simulation/terrain_gentle_20261124/global_reference。
"""
from pathlib import Path
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction

ROOT = Path(__file__).resolve().parents[3]


def setup(context):
    value = context.launch_configurations
    command = [value['python'], '-u', '-m', 'common.planning.vst_reference',
        '--tomogram', value['tomogram'], '--native-dir', value['native_dir'], '--output', value['output']]
    return [ExecuteProcess(cmd=command, cwd=str(ROOT), output='screen', additional_env={
        'PYTHONPATH': str(ROOT)+os.pathsep+os.environ.get('PYTHONPATH', ''),
        'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'})]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('python', default_value='/home/cjh/glocal-nav2/.venv_global_planner/bin/python'),
        DeclareLaunchArgument('native_dir', default_value='/home/cjh/glocal-nav2/install/global_planner/lib/global_planner/native'),
        DeclareLaunchArgument('tomogram', default_value=str(ROOT/'datasets/simulation/terrain_gentle_20261124/global_reference/vst_nominal.pickle')),
        DeclareLaunchArgument('output', default_value=str(ROOT/'outputs/entry_global_reference')),
        OpaqueFunction(function=setup)])
