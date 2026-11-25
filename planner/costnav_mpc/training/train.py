"""Train spatial cost/distance fields from random GT queries, without expert matching."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from planner.costnav_mpc.configs.defaults import Config,dump
from planner.costnav_mpc.models.cost_field import CostField,TYPE


def tensors(path,device):
    with np.load(path) as data:
        return {k:torch.as_tensor(data[k].astype(np.float32),device=device) for k in data.files}


def losses(model,batch):
    encoded=model.encode(batch['patch'])
    query=batch['query']
    distance,cost=model.query(encoded,query)
    # Finite spatial differences permit ordinary first-order training through
    # grid_sample. No GPMP positions, time or velocities enter this function.
    gradients=[]
    for axis in range(2):
        delta=torch.zeros_like(query); delta[...,axis]=.05
        plus,_=model.query(encoded,query+delta)
        minus,_=model.query(encoded,query-delta)
        gradients.append((plus-minus)/.1)
    gradient=torch.stack(gradients,dim=-1)
    mask=batch['gradient_valid']
    gd=F.smooth_l1_loss(gradient,batch['gradient'],reduction='none').mean(-1)
    gd=(gd*mask).sum()/mask.sum().clamp(min=1)
    d=F.smooth_l1_loss(distance,batch['distance'])
    c=F.smooth_l1_loss(cost,batch['cost'])
    total=d+c+.2*gd
    metrics=dict(loss=total,distance_loss=d,cost_loss=c,gradient_loss=gd,
                 distance_mae=(distance-batch['distance']).abs().mean(),
                 cost_mae=(cost-batch['cost']).abs().mean())
    return total,metrics


def run(dataset,output,epochs,resume=None,device='cuda',review_every=3,review_output=None,stop_after=None):
    cfg=Config()
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    torch.set_num_threads(1)
    if device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Run in the GPU-enabled environment.')
    output.mkdir(parents=True,exist_ok=True)
    model=CostField().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    history=[]; first=0; best=float('inf')
    if resume:
        saved=torch.load(resume,map_location=device,weights_only=True)
        if saved['type']!=TYPE: raise ValueError('Incompatible checkpoint')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        history=saved['history']; first=saved['epoch']; best=saved['best']
        torch.set_rng_state(saved['rng'].cpu())
        if device=='cuda' and saved.get('cuda_rng') is not None:
            torch.cuda.set_rng_state(saved['cuda_rng'].cpu())
    if epochs<=first:
        raise ValueError(f'Target epoch {epochs} must exceed resumed epoch {first}')
    last=epochs if stop_after is None else min(epochs,stop_after)
    if last<=first:
        raise ValueError('--stop-after must exceed the resumed epoch')
    train=tensors(dataset/'train_static.npz',device)
    validation=tensors(dataset/'validation_static.npz',device)
    manifest=json.loads((dataset/'manifest.json').read_text())
    for epoch in range(first+1,last+1):
        started=perf_counter(); model.train(); totals=[]
        order=torch.randperm(len(train['patch']),device=device)
        for ids in order.split(16):
            optimizer.zero_grad(set_to_none=True)
            loss,metrics=losses(model,{k:v[ids] for k,v in train.items()})
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            optimizer.step()
            totals.append({k:float(v.detach()) for k,v in metrics.items()})
        model.eval(); vals=[]
        with torch.no_grad():
            for ids in torch.arange(len(validation['patch']),device=device).split(16):
                _,metrics=losses(model,{k:v[ids] for k,v in validation.items()})
                vals.append({k:float(v) for k,v in metrics.items()})
        row=dict(epoch=epoch,seconds=perf_counter()-started,
                 train={k:float(np.mean([v[k] for v in totals])) for k in totals[0]},
                 validation={k:float(np.mean([v[k] for v in vals])) for k in vals[0]})
        history.append(row)
        improved=row['validation']['loss']<best
        best=min(best,row['validation']['loss'])
        saved=dict(type=TYPE,model=model.state_dict(),optimizer=optimizer.state_dict(),
                   epoch=epoch,history=history,best=best,rng=torch.get_rng_state(),
                   cuda_rng=torch.cuda.get_rng_state() if device=='cuda' else None,
                   target_epochs=epochs,
                   dataset=str(dataset.resolve()),expert_matching_loss=False,
                   braking_risk_loss=False,stopping='zero velocity at every local goal')
        torch.save(saved,output/'last.pt')
        if improved: torch.save(saved,output/'best.pt')
        if epoch%3==0 or (review_every and epoch%review_every==0):
            torch.save(saved,output/f'epoch_{epoch:02d}.pt')
        dump(output/'training.json',dict(type=TYPE,history=history,complete=epoch==epochs,
             target_epochs=epochs,epochs_completed=epoch,dataset=str(dataset.resolve()),
             split_counts=manifest['splits'],expert_matching_loss=False,braking_risk_loss=False,
             stopping=saved['stopping'],checkpoint_selection='validation static-field loss'))
        print(json.dumps(row),flush=True)
        if review_every and epoch%review_every==0:
            from planner.costnav_mpc.evaluation.rollout import run as evaluate
            destination=(review_output if review_output is not None else output/'rollouts')
            evaluate(dataset,output/f'epoch_{epoch:02d}.pt',destination/f'epoch_{epoch:02d}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--resume',type=Path)
    p.add_argument('--device',default='cuda')
    p.add_argument('--review-every',type=int,default=3,help='Full validation rollout period, 0 disables')
    p.add_argument('--review-output',type=Path)
    p.add_argument('--stop-after',type=int,help='Stop this chunk at the given epoch while retaining --epochs as the total target')
    a=p.parse_args()
    if a.review_every<0: p.error('--review-every must be nonnegative')
    run(a.dataset,a.output,a.epochs,a.resume,a.device,a.review_every,a.review_output,a.stop_after)


if __name__=='__main__': main()
