"""30-epoch staged training, checkpoint provenance and scheduled visual review."""
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time
import numpy as np
import torch
from planner.costnav_mpc.learning.physical_field.config import Config,dump
from planner.costnav_mpc.learning.physical_field.prepare import sha
from . import MODEL_TYPE,DATA_TYPE
from .model import LayeredRiskValue
from .runtime import WindowDataset,collate,to_device,predictions
from .loss import compute
from .evaluate import evaluate
from .review import render


def atomic_save(path,payload):
    temporary=path.with_suffix('.tmp');torch.save(payload,temporary);temporary.replace(path)


def train(args):
    root=Path(args.dataset);manifest=json.loads((root/'manifest.json').read_text());fingerprint=sha(root/'manifest.json')
    validation=json.loads((root/'validation.json').read_text())
    if manifest['type']!=DATA_TYPE or not manifest['complete'] or manifest['actual_windows']<6000:
        raise ValueError('Training requires completed 6000-window v2 branch data')
    if fingerprint!=args.reviewed_manifest_sha256 or validation['manifest_sha256']!=fingerprint or not validation['passed']:
        raise ValueError('Data fingerprint or validation mismatch')
    if not 6<=args.epochs<=30:raise ValueError('Curriculum uses 6 to 30 epochs')
    if args.microbatch not in (1,2,4,8,16):raise ValueError('Microbatch must divide effective batch 16')
    cfg=Config();random.seed(cfg.seed);np.random.seed(cfg.seed);torch.manual_seed(cfg.seed);torch.set_num_threads(1)
    if str(args.device).startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    model=LayeredRiskValue(cfg).to(args.device);optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    output=Path(args.output);output.mkdir(parents=True,exist_ok=args.resume)
    source_fingerprints={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}
    train_rows=[r for r in manifest['windows'] if r['split']=='train'];val_rows=[r for r in manifest['windows'] if r['split']=='validation']
    data=WindowDataset(root,train_rows)
    loader=torch.utils.data.DataLoader(data,batch_size=args.microbatch,shuffle=True,num_workers=args.workers,
          collate_fn=collate,pin_memory=str(args.device).startswith('cuda'),persistent_workers=args.workers>0,
          generator=torch.Generator().manual_seed(cfg.seed))
    history=[];stage=0;stage_start=1;curriculum_complete=False;best={};eligible_best={};total_started=time.perf_counter();first_epoch=1
    record=dict(type=MODEL_TYPE,data_type=DATA_TYPE,dataset=str(root.resolve()),dataset_sha256=fingerprint,seed=cfg.seed,
                complete=False,curriculum_complete=False,online_entry_changed=False,upstream_models_frozen=True,
                parameters=sum(p.numel() for p in model.parameters()),effective_batch=16,microbatch=args.microbatch,
                optimizer=dict(type='AdamW',lr=1e-3,weight_decay=1e-4,gradient_clip=5),
                model_source_sha256=source_fingerprints,history=history)
    if args.resume:
        record=json.loads((output/'training.json').read_text())
        if record['complete']:raise ValueError('Training is already complete')
        saved=torch.load(output/'latest.pt',map_location=args.device,weights_only=True)
        if saved['dataset_sha256']!=fingerprint:raise ValueError('Resume data fingerprint mismatch')
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        history=saved.get('curriculum_history',record['history']);record['history']=history
        stage=saved['next_stage'];stage_start=saved['stage_started'];first_epoch=saved['epoch']+1
        curriculum_complete=saved.get('curriculum_complete',record['curriculum_complete'])
        for row in history:
            if 'validation' not in row:continue
            k=row['stage'];v=row['validation']['loss'];best[k]=min(best.get(k,float('inf')),v)
            if row.get('stage_passed'):eligible_best[k]=min(eligible_best.get(k,float('inf')),v)
        if 'rng_cpu' in saved:torch.set_rng_state(saved['rng_cpu'].cpu())
        if 'rng_cuda' in saved and torch.cuda.is_available():torch.cuda.set_rng_state_all([s.cpu() for s in saved['rng_cuda']])
        if 'loader_rng' in saved:loader.generator.set_state(saved['loader_rng'].cpu())
        record['resumed_from_epoch']=saved['epoch']
    dump(output/'training.json',record)
    for epoch in range(first_epoch,args.epochs+1):
        model.train();optimizer.zero_grad(set_to_none=True);started=time.perf_counter();count=0;accumulated=0;loss_sum=0.;parts={}
        for iteration,batch in enumerate(loader):
            records=[to_device(d,args.device) for d in batch];encoded=model.encode_many(records);losses=[]
            denominator=min(16,len(data)-(count-accumulated))
            for d,e in zip(records,encoded):
                risk,value,goal=predictions(model,e,d,stage);loss,metrics=compute(risk,value,goal,d,stage)
                if not bool(torch.isfinite(loss)):raise FloatingPointError(f'Non-finite loss at epoch {epoch}, batch {iteration}')
                losses.append(loss);loss_sum+=float(loss.detach())
                for key in ('value','branch','reachable','goal','cost','distance','direction'):parts[key]=parts.get(key,0.)+float(metrics[key].detach())
            (torch.stack(losses).sum()/denominator).backward();count+=len(records);accumulated+=len(records)
            if accumulated>=16 or count==len(data):
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step();optimizer.zero_grad(set_to_none=True);accumulated=0
            if (iteration+1)%40==0:
                progress=dict(epoch=epoch,stage=stage,windows=count,total=len(data),loss=loss_sum/count,elapsed_s=time.perf_counter()-started)
                dump(output/'progress.json',progress);print(json.dumps(dict(progress=progress)),flush=True)
        item=dict(epoch=epoch,stage=stage,local_goal_distance=cfg.horizon_distances[stage],train_loss=loss_sum/count,
                  train_parts={k:v/count for k,v in parts.items()},train_seconds=time.perf_counter()-started)
        payload=lambda:dict(type=MODEL_TYPE,data_type=DATA_TYPE,model=model.state_dict(),config=cfg.record(),epoch=epoch,stage=item['stage'],
                            dataset_sha256=fingerprint,model_source_sha256=source_fingerprints,validation=item.get('validation'))
        if epoch%3==0:
            metrics=evaluate(model,root,val_rows,stage);item['validation']=metrics
            render(root,output/f'review_epoch_{epoch:02d}',val_rows,model,stage)
            ready=(epoch-stage_start+1>=6 and metrics['ranking_accuracy']>=.85 and metrics['height_groups_evaluated']>0
                   and metrics['height_group_accuracy']>=.9 and metrics['illegal_edges']==0 and metrics['wrong_floor_arrivals']==0)
            item['stage_passed']=ready
            directory=output/f'stage_{stage}';directory.mkdir(exist_ok=True)
            if metrics['loss']<best.get(stage,float('inf')):
                best[stage]=metrics['loss'];atomic_save(directory/'best.pt',payload())
            if ready and metrics['loss']<eligible_best.get(stage,float('inf')):
                eligible_best[stage]=metrics['loss'];atomic_save(directory/'best_qualified.pt',payload())
            if ready and stage==2:curriculum_complete=True
            atomic_save(output/f'epoch_{epoch:02d}.pt',payload())
            if ready and stage<2:stage+=1;stage_start=epoch+1;item['advanced_to_stage']=stage
        history.append(item)
        atomic_save(output/'latest.pt',dict(**payload(),optimizer=optimizer.state_dict(),next_stage=stage,stage_started=stage_start,
                    rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                    loader_rng=loader.generator.get_state(),curriculum_history=history,curriculum_complete=curriculum_complete))
        record.update(epochs_completed=epoch,final_trained_stage=item['stage'],next_stage=stage,curriculum_complete=curriculum_complete,
                      elapsed_seconds=time.perf_counter()-total_started)
        dump(output/'training.json',record);print(json.dumps(item),flush=True)
    trained_stage=history[-1]['stage'];selected=output/f'stage_{trained_stage}'/('best_qualified.pt' if trained_stage==2 and curriculum_complete else 'best.pt')
    shutil.copyfile(selected,output/'best.pt');saved=torch.load(output/'best.pt',map_location=args.device,weights_only=True)
    model.load_state_dict(saved['model']);test_rows=[r for r in manifest['windows'] if r['split']=='test']
    test=evaluate(model,root,test_rows,saved['stage']);test.update(checkpoint_sha256=sha(output/'best.pt'),checkpoint_epoch=saved['epoch'],checkpoint_stage=saved['stage'],dataset_sha256=fingerprint)
    dump(output/'test.json',test);render(root,output/'test_review',test_rows,model,saved['stage'])
    heldout_passed=bool(test['ranking_accuracy']>=.85 and test['height_groups_evaluated']>0 and test['height_group_accuracy']>=.9
                       and test['illegal_edges']==0 and test['wrong_floor_arrivals']==0)
    record.update(complete=True,selected_checkpoint=str((output/'best.pt').resolve()),selected_checkpoint_sha256=sha(output/'best.pt'),
                  selected_epoch=saved['epoch'],selected_stage=saved['stage'],test_report='test.json',
                  heldout_test_passed=heldout_passed,integration_ready=bool(curriculum_complete and saved['stage']==2 and heldout_passed))
    dump(output/'training.json',record);print(json.dumps(dict(training_complete=True,curriculum_complete=curriculum_complete,selected_stage=saved['stage'],output=str(output))),flush=True)
