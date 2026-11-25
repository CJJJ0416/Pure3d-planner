"""Independent, explicit stage entry points. Prepare never starts training."""
import argparse
from pathlib import Path

from .config import DEFAULT_SOURCE
from .prepare import DEFAULT_SEED_DATASET


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    v = sub.add_parser('validation-scene'); v.add_argument('--output', type=Path, required=True)
    v.add_argument('--seed', type=int, default=821112); v.add_argument('--build-map', action='store_true')
    v = sub.add_parser('prepare'); v.add_argument('--output', type=Path, required=True)
    v.add_argument('--seed-dataset', type=Path, default=DEFAULT_SEED_DATASET)
    v.add_argument('--windows', type=int, default=300)
    v.add_argument('--reviewed-pilot', type=Path); v.add_argument('--reviewed-pilot-sha')
    v = sub.add_parser('curate'); v.add_argument('--source',type=Path,required=True)
    v.add_argument('--pilot',type=Path,required=True);v.add_argument('--output',type=Path,required=True)
    v = sub.add_parser('validate'); v.add_argument('--dataset', type=Path, required=True)
    v = sub.add_parser('review'); v.add_argument('--dataset', type=Path, required=True); v.add_argument('--output', type=Path, required=True)
    v = sub.add_parser('preflight'); v.add_argument('--dataset', type=Path, required=True); v.add_argument('--output', type=Path, required=True)
    v = sub.add_parser('report'); v.add_argument('--dataset', type=Path, required=True); v.add_argument('--output', type=Path, required=True)
    v = sub.add_parser('status'); v.add_argument('--progress', type=Path, required=True)
    v.add_argument('--watch', action='store_true'); v.add_argument('--interval', type=float, default=1.)
    v = sub.add_parser('train'); v.add_argument('--dataset', type=Path, required=True); v.add_argument('--output', type=Path, required=True)
    v.add_argument('--reviewed-manifest-sha256', required=True); v.add_argument('--device', default='cuda'); v.add_argument('--epochs', type=int, default=30)
    v.add_argument('--expected-windows', type=int, choices=(600,6000), default=6000)
    v.add_argument('--dagger-per-round', type=int, default=512)
    args = p.parse_args()
    if args.command == 'validation-scene':
        from .validation_scene import prepare
        prepare(args.output, args.seed, args.build_map)
    elif args.command == 'prepare':
        from .prepare import prepare
        prepare(args.output, args.seed_dataset, windows=args.windows,
                reviewed_pilot=args.reviewed_pilot, reviewed_sha=args.reviewed_pilot_sha)
    elif args.command == 'curate':
        from .curate import curate
        curate(args.source,args.pilot,args.output)
    elif args.command == 'validate':
        from .validate import validate
        result = validate(args.dataset); print(result)
        if not result['passed']:
            raise SystemExit(1)
    elif args.command == 'review':
        from .review import render
        render(args.dataset, args.output)
    elif args.command == 'preflight':
        from .checks import preflight
        print(preflight(args.dataset, args.output))
    elif args.command == 'report':
        from .report import write
        print(write(args.dataset, args.output))
    elif args.command == 'status':
        from .progress import display
        display(args.progress, args.watch, args.interval)
    elif args.command == 'train':
        from .train import train
        train(args)


if __name__ == '__main__':
    main()
