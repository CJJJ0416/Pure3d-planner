import argparse
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description='CostNav-MPC explicit branch supervision on layered GT maps')
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare');p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=4)
    p=sub.add_parser('validate');p.add_argument('--dataset',type=Path,required=True)
    p=sub.add_parser('review');p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--two-d-only',action='store_true',help='Draw 2D cost/path panels from existing examples.json')
    p=sub.add_parser('train');p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--reviewed-manifest-sha256',required=True);p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--device',default='cuda');p.add_argument('--microbatch',type=int,default=4);p.add_argument('--workers',type=int,default=2)
    p.add_argument('--resume',action='store_true',help='Resume the same data/run from latest.pt after an interrupted epoch')
    args=parser.parse_args()
    if args.command=='prepare':
        from .data import prepare
        prepare(args.source,args.output,workers=args.workers)
    elif args.command=='validate':
        from .validate import validate
        validate(args.dataset)
    elif args.command=='review':
        from .review import render,render_2d
        if args.two_d_only:render_2d(args.dataset,args.output)
        else:render(args.dataset,args.output)
    else:
        from .train import train
        train(args)


if __name__=='__main__':main()
