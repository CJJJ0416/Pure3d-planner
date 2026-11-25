"""Generate and inspect a small action-conditioned future-cost pilot. No training."""
import argparse
from pathlib import Path
import sys

from .core import initialise_output, resolve_config
from .pipeline import predict_cases, scan_cases, verify_cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('config.json'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--stage', choices=['all', 'scan', 'predict', 'render', 'verify'], default='all')
    parser.add_argument('--cases', nargs='+', default=['all'])
    args = parser.parse_args()
    cfg = resolve_config(args.config, args.output, args.device)
    cases = [case for case in cfg['cases'] if args.cases == ['all'] or case['id'] in args.cases]
    if not cases or (args.cases != ['all'] and len(cases) != len(set(args.cases))):
        parser.error('Unknown case. Choose all, down_f1_to_f0, down_f2_to_f1, up_f0_to_f1, flat_obstacle_edge.')
    initialise_output(cfg)
    if args.stage in ('all', 'scan'):
        scan_cases(cfg, cases)
    if args.stage in ('all', 'predict'):
        predict_cases(cfg, cases)
    if args.stage in ('all', 'verify'):
        verify_cases(cfg, cases)
    if args.stage in ('all', 'render'):
        from .visualize import render_case, render_summary
        for case in cases:
            render_case(cfg, case)
        render_summary(cfg, cases)
    return 0


if __name__ == '__main__':
    sys.exit(main())
