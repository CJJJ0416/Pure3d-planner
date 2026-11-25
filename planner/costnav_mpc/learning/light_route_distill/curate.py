"""Clean a failed expansion into 600 balanced, diverse local GT tasks.

Source data stay immutable. Near duplicates must have the same XYZ goal,
starts within 0.2m, and physical-map Jaccard >=0.9. No area/cost relabeling.
"""
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial.distance import cdist

from . import DATA_TYPE
from .config import Config, save, sha
from .data import load_state, local_raw, build_record
from .prepare import hard_query_nodes
from .progress import write_progress, bar
from common.mapping.tomogram import Tomogram

KINDS=('flat','detour','up','down','height_pair')


def goal_key(row):
    return (row['split'],row['map_role'],*np.rint(row['_goal']*10000).astype(int).tolist())


def task_key(row):
    return (*goal_key(row),*np.rint(row['_start']*10000).astype(int).tolist())


@lru_cache(maxsize=600)
def physical_keys(file):
    with np.load(file) as data:
        p=np.ascontiguousarray(data['physical_id'],dtype=np.int64)
    return np.sort(p.view([('x','<i8'),('y','<i8'),('z','<i8')]).reshape(-1))


def overlap(a,b):
    x,y=physical_keys(a['_file']),physical_keys(b['_file'])
    intersection=len(np.intersect1d(x,y,assume_unique=True))
    return intersection/(len(x)+len(y)-intersection)


def task_kind_valid(kind,dz):
    if kind=='up':return dz>.15
    if kind=='down':return dz<-.15
    if kind=='flat':return abs(dz)<=.15
    if kind=='height_pair':return abs(dz)>.15
    return True


def farthest_order(rows):
    if len(rows)<2:return rows
    positions=np.array([r['_start'] for r in rows]);distance=cdist(positions,positions)
    first=next((i for i,r in enumerate(rows) if r['sample_origin']=='recursive_teacher'),0)
    order=[first];minimum=distance[first].copy();minimum[first]=-np.inf
    while len(order)<len(rows):
        i=int(np.argmax(minimum));order.append(i)
        minimum=np.minimum(minimum,distance[i]);minimum[order]=-np.inf
    return [rows[i] for i in order]


def balanced_order(rows,rng):
    groups=defaultdict(list)
    for r in rows:groups[(r.get('episode_id'),r['kind'],goal_key(r))].append(r)
    queues=[farthest_order(group) for group in groups.values()]
    rng.shuffle(queues)
    for at in range(max(map(len,queues),default=0)):
        for group in queues:
            if at<len(group):yield group[at]


def curate(source,pilot,output):
    source,pilot,output=map(lambda p:Path(p).resolve(),(source,pilot,output))
    if output.exists():raise ValueError('Use a fresh curated output directory')
    output.mkdir(parents=True);(output/'states').mkdir();(output/'mined').mkdir()
    m=json.loads((source/'incomplete.json').read_text());p=json.loads((pilot/'manifest.json').read_text())
    if m['type']!=DATA_TYPE or m['maps']!=p['maps']:raise ValueError('Source contracts/maps differ')
    shutil.copyfile(source/'validation_owner.npy',output/'validation_owner.npy')
    rng=np.random.default_rng(Config().seed);pool=[];seen=set();rejections=Counter();selected=[];selected_by_goal=defaultdict(list)
    remaining={s:dict(zip(KINDS,(n//5,round(.3*n),n//5,n//5,n-round(.3*n)-3*(n//5))))
               for s,n in (('train',420),('validation',90),('test',90))}
    report=dict(m,type=DATA_TYPE,complete=False,actual_windows=0,auxiliary_windows=0,windows=[],aux_windows=[],
        stage='curated_600',expected_windows=600,training_started=False,approval_required_before_training=False,
        user_authorization='修复失败问题，然后进行数据清洗，将6000条减少到600条数据，然后开始30轮训练',
        source_pool_manifests=[dict(file=str(source/'incomplete.json'),sha256=sha(source/'incomplete.json')),
                               dict(file=str(pilot/'manifest.json'),sha256=sha(pilot/'manifest.json'))],
        curation=dict(start_radius_m=.2,map_jaccard_min=.9,same_goal_includes_z=True,
                      priority='recursive states, diverse episode/goal groups, farthest positions',
                      label_changes=False,point_or_cost_changes=False),failures={},
        generator_sha256={f.name:sha(f) for f in Path(__file__).parent.glob('*.py')})

    def add(row,file):
        file=Path(file).resolve()
        with np.load(file) as data:
            start,goal=data['start_xyz'].copy(),data['goal_xyz'].copy()
            if not bool(data['score_supervised']):return
        if not task_kind_valid(row['kind'],float(goal[2]-start[2])):
            rejections['category_height_mismatch']+=1;return
        row=dict(row,_file=str(file),_start=start,_goal=goal)
        key=task_key(row)
        if key in seen:rejections['exact_task_duplicate']+=1;return
        seen.add(key);pool.append(row)

    # Real recursive states enter first so duplicate off-route copies cannot
    # displace the original rollout provenance.
    for episode in m['episodes']:
        data=json.loads(Path(episode['file']).read_text())
        for r in data['records']:
            add(dict(r,split=episode['split'],kind=episode['kind'],connector=episode.get('connector'),
                map_role=episode['map_role'],episode_id=episode['id'],source_route=episode['source_route'],
                episode_step=r['step'],pair_group=None,sample_origin='recursive_teacher',episode_complete=episode['complete']),r['file'])
    for root,rows in ((pilot,p['windows']),(source,m['windows'])):
        for row in rows:add(row,root/row['file'])
    report['curation']['candidate_pool']=len(pool)
    save(output/'pool_summary.json',dict(candidates=len(pool),rejections=dict(rejections),
        by_split_kind={str(k):v for k,v in Counter((r['split'],r['kind']) for r in pool).items()}))

    def notify(phase='cleaning'):
        report.update(actual_windows=len(selected),failures=dict(rejections))
        write_progress(output/'progress.json',report,phase,len(selected),600,'清洗后主样本',bars=dict(
            data=bar(len(selected),600,'清洗后主样本'),training=bar(0,30,'训练轮次')))

    def duplicate(row):
        for other in selected_by_goal[goal_key(row)]:
            if np.linalg.norm(row['_start']-other['_start'])<=.20001 and overlap(row,other)>=.9:
                return True
        return False

    def accept(row):
        if remaining[row['split']][row['kind']]<=0:return False
        if any(task_key(row)==task_key(other) for other in selected_by_goal[goal_key(row)]):return False
        if duplicate(row):rejections['near_task_duplicate']+=1;return False
        number=len(selected);file=f'states/main_{number:05d}.npz';src=Path(row['_file'])
        if row.get('sha256') and row['sha256']!=sha(src):raise ValueError('Source hash mismatch')
        shutil.copyfile(src,output/file)
        saved={k:v for k,v in row.items() if not k.startswith('_')}
        saved.update(id=number,file=file,sha256=sha(output/file),main=True,source_file=str(src),source_sha256=sha(src),
                     goal_delta_z=float(row['_goal'][2]-row['_start'][2]))
        report['windows'].append(saved);selected.append(row);selected_by_goal[goal_key(row)].append(row)
        remaining[row['split']][row['kind']]-=1
        if len(selected)%10==0:notify()
        return True

    contexts={}
    def mine(split,required,hard_only=True):
        role='independent_validation' if split=='validation' else 'base'
        if role not in contexts:
            key='validation' if role=='independent_validation' else 'base'
            tomo=Tomogram.read(m['maps'][key]['path'])
            owner=np.load(output/'validation_owner.npy' if key=='validation' else Path(m['source_manifest']).parent/'owner.npy')
            contexts[role]=(tomo,owner)
        tomo,owner=contexts[role];attempts=0
        bases=[r for r in pool if r['split']==split and remaining[split][r['kind']]>0]
        # No weakening of the hard-example quota and no normal-example fill
        # masquerading as hard coverage. Stop explicitly if the geometry cannot supply it.
        for base in balanced_order(bases,rng):
            if remaining[split][base['kind']]<=0:continue
            raw=load_state('/',dict(file=base['_file']))
            if hard_only:
                nodes=hard_query_nodes(raw,rng,limit=64)
            else:
                nodes=np.flatnonzero(np.isfinite(raw['node_value'])
                    &(np.linalg.norm(raw['node_xyz']-raw['start_xyz'],axis=1)<=1.8)
                    &(np.linalg.norm(raw['node_xyz']-raw['goal_xyz'],axis=1)>.6))
                rng.shuffle(nodes);nodes=nodes[:160]
            for node in nodes:
                body=raw['node_xyz'][node]
                probe=dict(base,_start=body,_goal=raw['goal_xyz'])
                if task_key(probe) in seen or not task_kind_valid(base['kind'],float(raw['goal_xyz'][2]-body[2])):continue
                attempts+=1
                try:
                    candidate=local_raw(tomo,owner,body,('train','validation','test').index(split))
                    result,stats=build_record(candidate,raw['goal_xyz'],None,split,rng)
                    if hard_only and not stats['initial_away']:continue
                    result['final_goal_xyz']=raw['final_goal_xyz'].copy()
                    result['body_yaw']=np.float32(rng.uniform(-np.pi,np.pi))
                    file=output/'mined'/f'{split}_{attempts:05d}.npz'
                    np.savez_compressed(file,**result)
                    row=dict({k:v for k,v in base.items() if not k.startswith('_')},**stats)
                    row.update(_file=str(file),_start=result['start_xyz'],_goal=result['goal_xyz'],pair_group=None,
                        sample_origin='off_route_GT_query',curation_origin='additional_certified_hard_query' if hard_only else 'additional_diverse_query',sha256=sha(file))
                    seen.add(task_key(row))
                    if accept(row):
                        pool.append(row)
                        required-=1
                        if required<=0:return
                except ValueError as error:rejections[str(error)]+=1
                if attempts>=600:break
            if attempts>=600:break
        if required>0:raise RuntimeError(f'Insufficient diverse {"hard" if hard_only else "normal"} examples after cleaning: {split}, still need {required}')

    notify()
    for split,n in (('train',420),('validation',90),('test',90)):
        hard_target=int(np.ceil(n*Config().hard_fraction))
        for row in balanced_order([r for r in pool if r['split']==split and r['initial_away']],rng):
            if sum(r['split']==split and r['initial_away'] for r in selected)>=hard_target:break
            accept(row)
        missing=hard_target-sum(r['split']==split and r['initial_away'] for r in selected)
        if missing>0:mine(split,missing)
        for row in balanced_order([r for r in pool if r['split']==split],rng):accept(row)
        if any(remaining[split].values()):mine(split,sum(remaining[split].values()),hard_only=False)
        if any(remaining[split].values()):
            save(output/'incomplete.json',dict(report,remaining=remaining))
            raise RuntimeError(f'Insufficient diverse states after cleaning: {split}: {remaining[split]}')
        print(json.dumps(dict(split=split,accepted=n,hard=sum(r['split']==split and r['initial_away'] for r in selected)),ensure_ascii=False),flush=True)
    # Independent final check of the cleaning criterion, not just the sampler.
    near_pairs=0
    for group in selected_by_goal.values():
        for i,a in enumerate(group):
            for b in group[i+1:]:
                if np.linalg.norm(a['_start']-b['_start'])<=.20001 and overlap(a,b)>=.9:near_pairs+=1
    if near_pairs:raise RuntimeError('Cleaning left near-duplicate task pairs')
    report.update(complete=True,actual_windows=600,counts=dict(Counter(r['split'] for r in selected)),
        total_teacher_states=sum(e['states'] for e in m['episodes']),completed_episodes=sum(e['complete'] for e in m['episodes']))
    report['curation'].update(near_duplicate_pairs_after=near_pairs,split_kind_counts={str(k):v for k,v in Counter((r['split'],r['kind']) for r in selected).items()},
        source_episode_counts={s:len(set(r['episode_id'] for r in selected if r['split']==s)) for s in ('train','validation','test')})
    save(output/'manifest.json',report);notify('cleaning_complete')
    return report
