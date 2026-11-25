"""Parallel GT window crops from an already audited native route bank."""
import argparse
from collections import Counter
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
from common.planning.native_vst import native_log
from common.mapping.tomogram import Tomogram
from planner.costnav_mpc.learning.physical_field.config import Config,DEFAULT_MAP,DEFAULT_SCENE,dump
from planner.costnav_mpc.learning.physical_field.prepare import candidate_windows,make_window,sha
from planner.costnav_mpc.learning.physical_field.labels import LabelCache
from planner.costnav_mpc.learning.physical_field.splits import SPLITS

_state={}


def initialize(tomo,owner,root):
    global _state
    pid=mp.current_process().pid;context=native_log(root/f'window_worker_{pid}.log');context.__enter__()
    _state=dict(tomo=tomo,owner=owner,root=root,cfg=Config(),cache=LabelCache(root/'label_cache'/str(pid)),context=context)


def work(task):
    category,index,entries=task;result=[]
    rng=np.random.default_rng(np.random.SeedSequence([821111,category,index]))
    try:
        for row,station,occlude in entries:
            arrays,meta=make_window(_state['tomo'],_state['owner'],row,station,occlude,_state['root'],rng,_state['cfg'],_state['cache'])
            result.append((arrays,meta))
        return result,None
    except (ValueError,IndexError) as error:return [],str(error)


def prepare(args):
    root=args.output;cfg=Config();bank=json.loads((root/'routes.json').read_text())
    if not bank['complete']:raise ValueError('Native route bank incomplete')
    previous=None
    if (root/'manifest.json').exists():
        previous=json.loads((root/'manifest.json').read_text())
        if not args.resume or previous['complete']:raise ValueError('Raw GT windows already started. Use --resume for incomplete generation.')
    tomo=Tomogram.read(args.map);owner=np.load(root/'owner.npy');rng=np.random.default_rng(cfg.seed)
    pools=candidate_windows(bank,root,rng);seen={s:set() for s in SPLITS};failures=Counter();counts=Counter()
    report=dict(type='layered_risk_value_gt_v1',stage='full_gt_data',config=cfg.record(),map=str(args.map.resolve()),
                map_sha256=sha(args.map),scene_sha256=sha(args.scene),routes_sha256=sha(root/'routes.json'),
                seed=cfg.seed,frame='world',allocation=bank['allocation'],windows=[],complete=False,training_started=False,
                approval_required_before_training=True,reviewed_pilot_sha256=sha(args.reviewed_pilot),
                cost_semantics=dict(gt_gate=15.,gt_scale=50.,online_gate=.8,online_input_used=False),
                gpmp_usage='3D state/goal schedule only. No path or velocity imitation loss.',
                parallel_workers=args.workers,window_seed_policy='SeedSequence(821111, category, ordered_attempt)',
                generator_sha256=dict(source_prepare=sha(Path(__file__))))
    checked=json.loads((args.reviewed_pilot.parent/'validation.json').read_text())
    if not checked['passed'] or checked['manifest_sha256']!=report['reviewed_pilot_sha256']:raise ValueError('Reviewed source pilot hash mismatch')
    (root/'windows').mkdir(exist_ok=True);totals=dict(train=3600,validation=800,test=1600);category=0
    if previous is not None:
        if previous['map_sha256']!=report['map_sha256'] or previous['routes_sha256']!=report['routes_sha256']:
            raise ValueError('Resume requires the identical GT map and native route bank')
        retained=[]
        for split in SPLITS:
            for kind in ('flat','detour','up','down','height_pair'):
                rows=[r for r in previous['windows'] if r['split']==split and r['kind']==kind]
                if len(rows)!=totals[split]//5:break
                retained.extend(rows)
            else:continue
            break
        report['windows']=retained
        report['continuation']=dict(retained_complete_windows=len(retained),previous_generator_sha256=previous['generator_sha256'],
                                    partial_category_rebuilt=True,storage='uncompressed npz for fast training reads')
        for row in retained:
            with np.load(root/row['file']) as d:seen[row['split']].update(tuple(v) for v in d['physical_id'])
            counts[(row['split'],row['kind'])]+=1
        dump(root/'manifest.json',report)
    context=mp.get_context('fork')
    with context.Pool(args.workers,initializer=initialize,initargs=(tomo,owner,root)) as pool:
        for split in SPLITS:
            for kind in ('flat','detour','up','down','height_pair'):
                choices=pools.get((split,kind),[]);target=totals[split]//5;accepted=0;at=0;attempt=0;category+=1
                if counts[(split,kind)]==target:
                    print(json.dumps(dict(split=split,kind=kind,retained=target)),flush=True);continue
                while accepted<target and at<len(choices):
                    tasks=[]
                    for _ in range(16):
                        if at>=len(choices):break
                        row,station,_=choices[at];at+=1
                        if kind=='height_pair':
                            if at>=len(choices):break
                            other,station2,_=choices[at];at+=1
                            if row['pair_group']!=other['pair_group']:raise ValueError('Broken native pair ordering')
                            entries=[(row,station,False),(other,station2,False)]
                        else:
                            entries=[(row,station,False)]
                            if attempt%7==0:entries.append((row,station,True))
                        tasks.append((category,attempt,entries));attempt+=1
                    for result,error in pool.imap(work,tasks,chunksize=1):
                        if error:failures[error]+=1;continue
                        if accepted>=target:continue
                        if len(result)>target-accepted:
                            if kind=='height_pair':continue
                            result=result[:target-accepted]
                        for arrays,meta in result:
                            keys={tuple(v) for v in arrays['physical_id']}
                            if any(keys&seen[s] for s in SPLITS if s!=split):raise RuntimeError('Cross-split physical input leak')
                            seen[split].update(keys);index=len(report['windows']);name=f'windows/{index:04d}.npz'
                            np.savez(root/name,**arrays);meta.update(id=index,file=name,sha256=sha(root/name))
                            report['windows'].append(meta);accepted+=1;counts[(split,kind)]+=1
                            if len(report['windows'])%100==0:
                                report['failures']=dict(failures);dump(root/'manifest.json',report)
                                print(json.dumps(dict(windows=len(report['windows']),split=split,kind=kind,accepted=accepted,target=target)),flush=True)
                report['failures']=dict(failures);dump(root/'manifest.json',report)
                print(json.dumps(dict(split=split,kind=kind,accepted=accepted,target=target,attempts=attempt)),flush=True)
                if accepted!=target:raise RuntimeError(f'Not enough strictly valid native windows: {split}/{kind}: {accepted}/{target}')
    queries=sum(r['queries'] for r in report['windows']);nz=sum(r['nonzero_delta_z_queries'] for r in report['windows'])
    report.update(actual_windows=len(report['windows']),nonzero_delta_z_fraction=nz/queries,split_physical_overlap=0,
                  split_input_physical_nodes={s:len(v) for s,v in seen.items()},
                  counts={f'{s}/{k}':v for (s,k),v in counts.items()},data_review_ready=True)
    report['complete']=len(report['windows'])==6000 and nz/queries>=.4
    dump(root/'manifest.json',report)
    if not report['complete']:raise ValueError('GT windows did not meet count/Z criteria')
    print(json.dumps(dict(complete=True,windows=len(report['windows']),manifest_sha256=sha(root/'manifest.json'))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--reviewed-pilot',type=Path,required=True);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--map',type=Path,default=DEFAULT_MAP);p.add_argument('--scene',type=Path,default=DEFAULT_SCENE)
    prepare(p.parse_args())
