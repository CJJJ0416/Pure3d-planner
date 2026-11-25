"""Training starts only on an explicitly reviewed, completed full GT dataset."""
import json
from pathlib import Path
import numpy as np
import torch
from . import MODEL_TYPE
from .config import Config,dump
from .model import LayeredRiskValue
from .loss import compute
from .evaluate import tensors,predict,evaluate
from .prepare import sha


def train(args):
    if sha(args.dataset/'manifest.json')!=args.reviewed_manifest_sha256:
        raise ValueError('Reviewed manifest SHA256 does not match this dataset')
    manifest=json.loads((args.dataset/'manifest.json').read_text())
    if not manifest['complete'] or manifest['actual_windows']<6000:
        raise ValueError('Review the pilot, then build and validate 6000 windows before training')
    validation=json.loads((args.dataset/'validation.json').read_text())
    if not validation['passed'] or validation.get('manifest_sha256')!=args.reviewed_manifest_sha256:
        raise ValueError('GT dataset validation failed or refers to a different manifest')
    if not 6<=args.epochs<=30:raise ValueError('Use at least 6 epochs and at most 30 for this curriculum')
    cfg=Config();torch.manual_seed(cfg.seed);np.random.seed(cfg.seed);torch.set_num_threads(1)
    model=LayeredRiskValue(cfg).to(args.device);optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    rows=[r for r in manifest['windows'] if r['split']=='train'];validation_rows=[r for r in manifest['windows'] if r['split']=='validation']
    output=args.output;output.mkdir(parents=True,exist_ok=False);rng=np.random.default_rng(cfg.seed)
    history=[];stage=0;stage_started=1;best=float('inf');curriculum_complete=False
    for epoch in range(1,args.epochs+1):
        model.train();optimizer.zero_grad(set_to_none=True);losses=[]
        for iteration,index in enumerate(rng.permutation(len(rows))):
            d=tensors(args.dataset/rows[index]['file'],args.device);_,risk,value,target=predict(model,d,stage)
            loss,_=compute(risk,value,target);(loss/16).backward();losses.append(float(loss.detach()))
            if (iteration+1)%16==0 or iteration+1==len(rows):
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step();optimizer.zero_grad(set_to_none=True)
        item=dict(epoch=epoch,stage=stage,local_goal_distance=cfg.horizon_distances[stage],train_loss=float(np.mean(losses)))
        if epoch%3==0:
            metrics=evaluate(model,args.dataset,validation_rows,stage);item['validation']=metrics
            from .training_review import render
            render(model,args.dataset,validation_rows,stage,output/f'review_epoch_{epoch:02d}')
            if metrics['loss']<best:
                best=metrics['loss'];torch.save(dict(type=MODEL_TYPE,model=model.state_dict(),config=cfg.record(),epoch=epoch,stage=stage,
                                                   dataset_sha256=args.reviewed_manifest_sha256),output/'best.pt')
            ready=(epoch-stage_started+1>=6 and metrics['ranking_accuracy']>=.85 and metrics['height_group_accuracy']>=.9 and metrics['illegal_edges']==0)
            if ready and stage==2:curriculum_complete=True
            if ready and stage<2:stage+=1;stage_started=epoch+1;best=float('inf');item['advanced_to_stage']=stage
            torch.save(dict(type=MODEL_TYPE,model=model.state_dict(),config=cfg.record(),epoch=epoch,stage=item['stage'],
                            dataset_sha256=args.reviewed_manifest_sha256),output/f'epoch_{epoch:02d}.pt')
        history.append(item);dump(output/'training.json',dict(model_type=MODEL_TYPE,dataset=str(args.dataset.resolve()),history=history,
             epochs_completed=epoch,complete=epoch==args.epochs,final_trained_stage=item['stage'],next_stage=stage,
             curriculum_complete=curriculum_complete,upstream_models_frozen=True,online_entry_changed=False))
        print(json.dumps(item),flush=True)
    # Held-out test is evaluated once, after checkpoint selection on validation only.
    saved=torch.load(output/'best.pt',map_location=args.device,weights_only=True);model.load_state_dict(saved['model'])
    tests=[r for r in manifest['windows'] if r['split']=='test']
    dump(output/'test.json',evaluate(model,args.dataset,tests,saved['stage']))
