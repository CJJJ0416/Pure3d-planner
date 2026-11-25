"""Checkpoint-only MAE/RMSE and loss monitoring. Never changes model weights.

Validation uses the same fixed 90 windows at every epoch, independent of the
active curriculum. Online SGD loss and fixed-validation loss are kept distinct.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

from . import MODEL_TYPE
from .config import Config,save,sha
from .data import load_state
from .model import LightRouteStudent,training_loss


class Errors:
    def __init__(self):self.count=0;self.absolute=0.;self.square=0.;self.signed=0.

    def add(self,prediction,target):
        p=np.asarray(prediction,dtype=np.float64);t=np.asarray(target,dtype=np.float64)
        if p.shape!=t.shape:raise ValueError('Prediction/target shape mismatch')
        if not np.isfinite(p).all() or not np.isfinite(t).all():raise ValueError('Non-finite predictions or targets')
        error=p-t;self.count+=error.size;self.absolute+=abs(error).sum();self.square+=np.square(error).sum();self.signed+=error.sum()

    def result(self):
        return dict(count=self.count,mae=float(self.absolute/self.count) if self.count else None,
            rmse=float(math.sqrt(self.square/self.count)) if self.count else None,
            bias=float(self.signed/self.count) if self.count else None)


@torch.no_grad()
def evaluate_checkpoint(dataset,checkpoint,output,split='validation'):
    torch.set_num_threads(1)
    dataset,checkpoint,output=map(Path,(dataset,checkpoint,output))
    m=json.loads((dataset/'manifest.json').read_text());data_sha=sha(dataset/'manifest.json')
    ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if ck['type']!=MODEL_TYPE or ck['dataset_sha256']!=data_sha:raise ValueError('Checkpoint/dataset identity mismatch')
    model=LightRouteStudent(Config(**ck['config']));model.load_state_dict(ck['model']);model.eval()
    rows=[r for r in m['windows'] if r['split']==split]
    error={k:Errors() for k in ('value','log_value','teacher_q','free_q')}
    parts={k:0. for k in ('route','preference','value','ranking')};loss_sum=0.;samples=[];unreachable=0
    for index,row in enumerate(rows):
        raw=load_state(dataset,row);loss,components,result=training_loss(model,raw,'cpu')
        if not torch.isfinite(loss):raise ValueError('Non-finite evaluation loss')
        loss_sum+=float(loss)
        for key in parts:parts[key]+=float(components[key])
        goal=torch.as_tensor(raw['goal_xyz'],dtype=torch.float32)
        valid=raw['value_query_valid'];nodes=raw['value_query_nodes'][valid];target=raw['value_query_target'][valid]
        predicted_log=model.query_value(result['encoded'],nodes,goal).numpy()
        value=np.expm1(predicted_log)
        error['value'].add(value,target);error['log_value'].add(predicted_log,np.log1p(target))
        mask=raw['score_valid'];teacher_q=result['q'].numpy()[mask]
        error['teacher_q'].add(teacher_q,raw['route_q'][mask])
        free=result['free_paths'];free_score=model.score(result['encoded'],free,int(raw['start_node']),goal)
        end=np.asarray([p[-1] for p in free]);remaining=raw['node_value'][end];finite=np.isfinite(remaining)
        unreachable+=int((~finite).sum())
        predicted_q=free_score['q'].numpy()[finite]
        actual_q=free_score['prefix'].numpy()[finite]+remaining[finite]
        error['free_q'].add(predicted_q,actual_q)
        samples.append(dict(id=row['id'],kind=row['kind'],loss=float(loss),value_count=int(valid.sum()),
            value_mae=float(np.abs(value-target).mean()),value_rmse=float(np.sqrt(np.square(value-target).mean())),
            teacher_q_mae=float(np.abs(teacher_q-raw['route_q'][mask]).mean())))
        if (index+1)%10==0:
            save(output.with_suffix('.progress.json'),dict(epoch=ck['epoch'],completed=index+1,total=len(rows),status='running'))
    means={k:v/len(rows) for k,v in parts.items()}
    result=dict(epoch=int(ck['epoch']),stage=int(ck['stage']),checkpoint=str(checkpoint.resolve()),checkpoint_sha256=sha(checkpoint),
        dataset_sha256=data_sha,split=split,windows=len(rows),device='cpu',model_mode='eval',
        loss_total=loss_sum/len(rows),loss_components=means,
        loss_definition='route + 0.5*(preference + value + ranking), window mean on fixed unaugmented validation',
        value=error['value'].result(),log_value=error['log_value'].result(),teacher_q=error['teacher_q'].result(),
        free_q=error['free_q'].result(),free_unreachable_endpoints=unreachable,
        error_units='V and Q: passage-weighted distance, not trav_cost probability. log_value: log1p(V).',
        aggregation='MAE/RMSE micro-averaged over valid finite queries/candidates. Loss averaged over windows.',
        gpmp_imitation_loss_added=False,parameters_updated=False,training_started_by_monitor=False,samples=samples)
    if abs(result['loss_total']-(means['route']+.5*sum(means[k] for k in ('preference','value','ranking'))))>1e-5:
        raise AssertionError('Loss components do not reconstruct total')
    save(output,result)
    save(output.with_suffix('.progress.json'),dict(epoch=ck['epoch'],completed=len(rows),total=len(rows),status='complete'))
    return result


def make_tables(run):
    run=Path(run);folder=run/'metrics';folder.mkdir(exist_ok=True)
    training=run/'train_30epochs';history=json.loads((training/'training.json').read_text())['history']
    measurements={int(p.stem.split('_')[-1]):json.loads(p.read_text()) for p in folder.glob('epoch_*.json') if '.progress' not in p.name}
    online={int(row['epoch']):row for row in history};epochs=sorted(set(online)|set(measurements));table=[]
    for epoch in epochs:
        a=online.get(epoch,{});b=measurements.get(epoch,{})
        row=dict(epoch=epoch,stage=b.get('stage',a.get('stage')),train_online_loss=a.get('loss'),
            active_validation_loss=a.get('validation',{}).get('loss'),fixed_validation_windows=b.get('windows'),
            fixed_validation_loss=b.get('loss_total'))
        for key in ('value','log_value','teacher_q','free_q'):
            for metric in ('mae','rmse'):row[f'{key}_{metric}']=b.get(key,{}).get(metric)
        for key in ('route','preference','value','ranking'):row[f'loss_{key}']=b.get('loss_components',{}).get(key)
        row['checkpoint_sha256']=b.get('checkpoint_sha256');table.append(row)
    if table:
        temporary=folder/'history.csv.tmp'
        with temporary.open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
        temporary.replace(folder/'history.csv')
    if measurements:
        latest=measurements[max(measurements)];save(folder/'latest.json',{k:v for k,v in latest.items() if k!='samples'})
    return table,measurements


def plot(run,table):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .review import style
    style();plt.rcParams.update({'pdf.fonttype':42,'font.size':10})
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    def line(ax,key,label,color,ls='-'):
        valid=[r for r in table if r.get(key) is not None]
        if valid:ax.plot([r['epoch'] for r in valid],[r[key] for r in valid],ls=ls,marker='o',ms=4,lw=1.8,color=color,label=label)
    ax=axes[0,0]
    line(ax,'train_online_loss','训练 loss（增强＋dropout）','#1a76af')
    line(ax,'active_validation_loss','课程内验证 loss','#777','--')
    line(ax,'fixed_validation_loss','固定全部90窗口验证 loss','#cc7935')
    ax.set(title='(a) 总 loss',ylabel='Loss（每窗口平均）')
    ax=axes[0,1];line(ax,'value_mae','V MAE','#1a76af');line(ax,'value_rmse','V RMSE','#b44570','--')
    ax.set(title='(b) 剩余通行价值 V：固定验证集',ylabel='加权通行距离误差')
    ax=axes[1,0];line(ax,'teacher_q_mae','教师候选 Q MAE','#1a76af');line(ax,'teacher_q_rmse','教师候选 Q RMSE','#b44570','--')
    line(ax,'free_q_mae','学生候选 Q MAE','#43804e',':');line(ax,'free_q_rmse','学生候选 Q RMSE','#b98a27','-.')
    ax.set(title='(c) 路线整段评分 Q：固定验证集',ylabel='加权通行距离误差')
    ax=axes[1,1]
    for key,label,color,ls in [('route','路线 CE','#1a76af','-'),('preference','偏好 loss','#cc7935','--'),
        ('value','价值 Smooth L1','#43804e',':'),('ranking','排序 loss','#b44570','-.')]:
        line(ax,f'loss_{key}',label,color,ls)
    ax.set(title='(d) 固定验证 loss 分项（未乘权重）',ylabel='Loss')
    for ax in axes.flat:
        ax.set_xlabel('训练轮次');ax.grid(alpha=.2);ax.set_ylim(bottom=0)
        if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8)
        else:ax.text(.5,.5,'等待 checkpoint 评估',ha='center',va='center',transform=ax.transAxes,color='#777')
        if table:ax.set_xlim(.5,max(4,max(r['epoch'] for r in table)+.5))
    fig.suptitle('600 条固定监督数据｜训练曲线与 MAE / RMSE\nCPU 只读 checkpoint 评估，训练权重与损失设置保持不变',fontsize=14)
    folder=Path(run)/'metrics';fig.savefig(folder/'curves.png',dpi=180,bbox_inches='tight');fig.savefig(folder/'curves.pdf',bbox_inches='tight');plt.close(fig)


def snapshot_checkpoints(run,dataset_sha):
    run=Path(run);folder=run/'metrics/checkpoints';folder.mkdir(parents=True,exist_ok=True)
    training=run/'train_30epochs'
    for source in sorted(training.glob('epoch_*.pt'))+[training/'latest.pt']:
        if not source.exists():continue
        if source.name.startswith('epoch_') and (folder/source.name).exists():continue
        temporary=folder/'incoming.pt'
        shutil.copyfile(source,temporary)
        ck=torch.load(temporary,map_location='cpu',weights_only=True)
        if ck['dataset_sha256']!=dataset_sha or ck['type']!=MODEL_TYPE:raise ValueError('Wrong run/checkpoint')
        target=folder/f'epoch_{int(ck["epoch"]):02d}.pt'
        if target.exists():temporary.unlink()
        else:temporary.replace(target)


def watch(run,dataset):
    torch.set_num_threads(1)
    run,dataset=Path(run).resolve(),Path(dataset).resolve();folder=run/'metrics';folder.mkdir(exist_ok=True)
    if (folder/'monitor.json').exists():raise RuntimeError('A metric monitor already exists. Inspect before restarting.')
    os.nice(5);data_sha=sha(dataset/'manifest.json');worker=None;pending=None;last_plot=None
    while True:
        snapshot_checkpoints(run,data_sha)
        table,measurements=make_tables(run)
        if worker is not None and worker.poll() is not None:
            if worker.returncode:
                save(folder/'failure.json',dict(checkpoint=str(pending),exit_code=worker.returncode,
                    log=str(folder/'worker.log')))
                raise RuntimeError('Checkpoint metric evaluation failed')
            worker=None;pending=None
            table,measurements=make_tables(run)
        train=json.loads((run/'train_30epochs/training.json').read_text())
        queue=[(p,folder/(p.stem+'.json'),'validation') for p in sorted((folder/'checkpoints').glob('epoch_*.pt'))
               if not (folder/(p.stem+'.json')).exists()]
        if train['complete']:
            selected=folder/'selected_checkpoint.pt'
            if not selected.exists():shutil.copyfile(train['selected_checkpoint'],selected)
            for split,name in [('validation','selected_model.json'),('test','test_selected_model.json')]:
                if not (folder/name).exists():queue.append((selected,folder/name,split))
        if worker is None and queue:
            pending,output,split=queue[0]
            with (folder/'worker.log').open('a') as log:
                worker=subprocess.Popen([sys.executable,'-m',__spec__.name,'evaluate','--dataset',str(dataset),
                    '--checkpoint',str(pending),'--output',str(output),'--split',split],
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MPLCONFIGDIR='/tmp/light_route_matplotlib'))
        signature=json.dumps(table,sort_keys=True)
        if table and signature!=last_plot:
            plot(run,table);last_plot=signature
        status='complete' if train['complete'] and not queue and worker is None else 'running'
        if (run/'failure.json').exists() and worker is None and not queue:status='training_failed'
        save(folder/'monitor.json',dict(status=status,supervisor_pid=os.getpid(),worker_pid=worker.pid if worker else None,
            current_checkpoint=str(pending) if pending else None,completed_epochs=sorted(measurements),
            pending_checkpoints=len(queue),dataset_sha256=data_sha,device='cpu',
            fixed_validation_windows=90,source_sha256=sha(Path(__file__)),updated_at=datetime.now(timezone.utc).isoformat()))
        if status in ('complete','training_failed'):break
        time.sleep(2)


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('evaluate');p.add_argument('--dataset',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True)
    p.add_argument('--split',choices=('validation','test'),default='validation')
    p=sub.add_parser('watch');p.add_argument('--run',required=True);p.add_argument('--dataset',required=True)
    args=parser.parse_args()
    if args.command=='evaluate':evaluate_checkpoint(args.dataset,args.checkpoint,args.output,args.split)
    else:watch(args.run,args.dataset)


if __name__=='__main__':main()
