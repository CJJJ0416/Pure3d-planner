"""Predict the rolling local traversability cloud in the real-robot map frame."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    'pure3d_runtime', Path(__file__).resolve().parents[1] / '_internal/runtime.py')
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


def generate_launch_description():
    return runtime.module_launch('common.cost.local', 'real', [
        ('config', runtime.ROOT / 'Entrance/config/real_bag.yaml', '局部 cost 配置'),
        ('model', 'tiny', '代价预测模型'),
        ('frame', 'map', '重力对齐的输出坐标系'),
        ('output', '', '代价预测运行目录'),
    ])
