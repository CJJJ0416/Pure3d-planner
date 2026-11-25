"""Execute the authorized GT data/validation/training sequence, without ROS."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from planner.costnav_mpc.learning.physical_field.prepare import sha
from planner.costnav_mpc.learning.physical_field.config import dump


def main(args):
    root=args.dataset;logs=args.logs;logs.mkdir(parents=True,exist_ok=True)
    status_path=logs/'pipeline_status.json';started=time.monotonic()
    status=dict(stage='waiting_source_windows',state='running',training_authorization='user: 执行训练方案',
                dataset=str(root.resolve()),run=str(args.run.resolve()),online_entry_changed=False)
    dump(status_path,status)
    source=root/'source_gt'
    while True:
        try:ready=json.loads((source/'manifest.json').read_text()).get('complete',False)
        except (FileNotFoundError,json.JSONDecodeError):ready=False
        if ready:break
        if time.monotonic()-started>3600:raise TimeoutError('Raw GT window generation did not complete in one hour')
        time.sleep(5)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLCONFIGDIR='/tmp/costnav_v2_mpl')
    def run(stage,command):
        status.update(stage=stage,state='running',elapsed_s=time.monotonic()-started,command=command)
        with (logs/(stage+'.log')).open('w') as stream:
            worker=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,env=env)
            status['pid']=worker.pid;dump(status_path,status);code=worker.wait()
        if code:
            status.update(state='failed',exit_code=code,elapsed_s=time.monotonic()-started);dump(status_path,status)
            raise RuntimeError(f'{stage} failed with exit {code}. See {logs/(stage+".log")}')
        print(json.dumps(dict(stage=stage,complete=True)),flush=True)
    python=sys.executable
    run('source_validation',[python,'-m','planner.costnav_mpc.learning.physical_field','validate','--dataset',str(source)])
    run('branch_labels',[python,'-m','planner.costnav_mpc','prepare','--source',str(source),'--output',str(root)])
    run('branch_validation',[python,'-m','planner.costnav_mpc','validate','--dataset',str(root)])
    run('data_review',[python,'-m','planner.costnav_mpc','review','--dataset',str(root),'--output',str(logs.parent/'data_review')])
    run('training',[python,'-m','planner.costnav_mpc','train','--dataset',str(root),'--output',str(args.run),
                    '--reviewed-manifest-sha256',sha(root/'manifest.json'),'--epochs','30','--device','cuda','--microbatch','4','--workers','2'])
    status.update(stage='complete',state='complete',elapsed_s=time.monotonic()-started);dump(status_path,status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--logs',type=Path,required=True)
    main(p.parse_args())
