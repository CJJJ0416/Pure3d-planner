"""Usage: python -m planner.costnav_mpc {plan,train,baseline} --help.

New training delegates to layered_risk_value. Legacy commands require the
explicit baseline namespace. No command enables a QP controller yet.
"""
import argparse
from pathlib import Path
import runpy
import sys

LEARNING_COMMANDS = ('prepare', 'validate', 'review', 'train')
BASELINE_COMMANDS = {
    'prepare': 'data', 'terrain': 'interactive_map', 'train': 'train',
    'evaluate': 'evaluate', 'report': 'report', 'replay': 'rviz',
    'interactive': 'interactive', 'distance-teacher': 'distance_teacher',
    'geodesic-teacher': 'geodesic_teacher',
}


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description='CostNav-MPC：已停用的学习规划实验。当前使用 CostNav-MPPI。',
        epilog='当前入口：python3 -m planner.mppi_planner --help。此处保留历史实验命令。')
    parser.add_argument('command', nargs='?', choices=('plan', *LEARNING_COMMANDS, 'baseline'))
    if not arguments or arguments[0] in ('-h', '--help'):
        parser.print_help()
        return
    command, *remaining = arguments
    if command == 'plan':
        options = argparse.ArgumentParser(description='查看停用前的历史设计文档')
        options.add_argument('--full', action='store_true', help='输出完整设计文档')
        args = options.parse_args(remaining)
        path = Path(__file__).parent / 'docs' / 'LAYERED_GRAPH_QP_MPC.md'
        print(path.read_text() if args.full else str(path.resolve()))
        return
    if command in LEARNING_COMMANDS:
        module = 'planner.costnav_mpc.learning.layered_risk_value'
        sys.argv = [module, command, *remaining]
        runpy.run_module(module, run_name='__main__', alter_sys=True)
        return
    if command == 'baseline':
        legacy = argparse.ArgumentParser(description='显式运行已封存的固定 Z 数值基线')
        legacy.add_argument('command', choices=BASELINE_COMMANDS)
        if not remaining or remaining[0] in ('-h', '--help'):
            legacy.print_help()
            return
        if remaining[0] not in BASELINE_COMMANDS:
            legacy.error('未知基线命令')
        module = 'planner.costnav_mpc.' + {'prepare': 'data.prepare', 'terrain': 'data.terrain', 'train': 'training.train', 'evaluate': 'evaluation.rollout', 'report': 'evaluation.report', 'replay': 'visualization.replay', 'interactive': 'visualization.interactive', 'distance-teacher': 'data.distance_teacher', 'geodesic-teacher': 'data.geodesic_teacher'}[remaining[0]]
        sys.argv = [module, *remaining[1:]]
        runpy.run_module(module, run_name='__main__', alter_sys=True)
        return
    parser.error('未知命令。新控制后端尚未接入。')


if __name__ == '__main__':
    main()
