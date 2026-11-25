import argparse
from pathlib import Path
from .config import DEFAULT_MAP,DEFAULT_SCENE


def main():
    p=argparse.ArgumentParser(description='Isolated layered GT risk/value component. Preview data before training.')
    sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare');a.add_argument('--map',type=Path,default=DEFAULT_MAP);a.add_argument('--scene',type=Path,default=DEFAULT_SCENE)
    a.add_argument('--output',type=Path,required=True);a.add_argument('--windows',type=int,default=300);a.add_argument('--reviewed-manifest-sha256')
    a.add_argument('--reviewed-pilot',type=Path,help='Reviewed 300-window manifest, required before expansion')
    a.add_argument('--rebuild-windows',action='store_true',help='Regenerate only this generated pilot from cached native routes')
    a=sub.add_parser('review');a.add_argument('--dataset',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    a=sub.add_parser('validate');a.add_argument('--dataset',type=Path,required=True)
    a=sub.add_parser('smoke');a.add_argument('--dataset',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    a.add_argument('--device',default='cpu')
    a=sub.add_parser('train');a.add_argument('--dataset',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    a.add_argument('--reviewed-manifest-sha256',required=True);a.add_argument('--epochs',type=int,default=30);a.add_argument('--device',default='cuda')
    args=p.parse_args()
    if args.command=='prepare':
        from .prepare import prepare
        prepare(args)
    elif args.command=='review':
        from .review import review
        review(args.dataset,args.output)
    elif args.command=='validate':
        from .validate import validate
        validate(args.dataset)
    elif args.command=='smoke':
        from .smoke import smoke
        smoke(args.dataset,args.output,args.device)
    else:
        from .train import train
        train(args)


if __name__=='__main__':main()
