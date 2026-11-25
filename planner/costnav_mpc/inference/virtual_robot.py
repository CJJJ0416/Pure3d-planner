"""Persistent numerical MPC worker. JSON pipe IPC keeps Torch separate from ROS Python."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from planner.costnav_mpc.configs.defaults import Config
from planner.costnav_mpc.geometry.fields import Scene
from planner.costnav_mpc.models.cost_field import load
from planner.costnav_mpc.control.mpc import CostMPC,State
from planner.costnav_mpc.evaluation.rollout import arrival_ready
from common.planning.native_search import native_log


class VirtualRobot:
    def __init__(self,folder,checkpoint,start):
        self.folder=folder;self.cfg=Config();torch.set_num_threads(1)
        with native_log(folder/'native.log'): self.scene=Scene(folder/'map.npz',self.cfg)
        self.model,self.saved=load(checkpoint)
        self.controller=CostMPC(self.model,self.scene,cfg=self.cfg)
        self.initial=np.asarray(start,dtype=float)
        if self.scene.raw([self.initial[:2]])[0]>self.cfg.raw_limit+1e-7:
            raise ValueError('Initial virtual odom is not in low cost')
        self.journal=(folder/'trajectory.jsonl').open('a',buffering=1)
        self.reset()

    def reset(self):
        self.state=State(self.initial.copy(),np.zeros(2),np.zeros(2))
        self.goal=None;self.active=False;self.paused=False;self.time=0.;self.dwell=0
        self.seq=0;self.status='waiting_goal';self.predicted=self.initial[None]
        self.best=float('inf');self.stale=0;self.controller.previous=None

    def set_goal(self,xyz,seq):
        self.goal=np.r_[np.asarray(xyz,dtype=float)[:2],self.initial[2]]
        self.seq=int(seq);self.active=False;self.paused=False;self.dwell=0
        self.controller.previous=None;self.best=float('inf');self.stale=0
        self.scene.cache.clear()
        if not np.isfinite(self.goal).all() or self.scene.raw([self.goal[:2]])[0]>self.cfg.raw_limit+1e-7:
            self.status='goal_rejected_high_cost';return
        try:self.field=self.scene.goal_field(self.goal,self.state.position[2])
        except ValueError:self.status='goal_rejected_height';return
        cell=np.rint((self.state.position[:2]-self.scene.origin)/self.cfg.resolution).astype(int)
        if not self.field.reachable[tuple(cell)]:
            self.status='goal_unreachable';return
        self.active=True;self.status='moving'

    def brake(self):
        s=self.state;cfg=self.cfg
        if np.linalg.norm(s.velocity)<1e-5 and np.linalg.norm(s.acceleration)<1e-4 and abs(s.yaw_rate)<1e-6:
            s.velocity[:]=0.;s.acceleration[:]=0.;s.yaw_rate=0.;return 0.
        profile=self.controller.braking.solve(s.velocity,s.acceleration)
        if profile is None:self.paused=True;self.status='control_infeasible';return 0.
        a=profile['acceleration'][0];v=profile['velocity'][1]
        p=s.position[:2]+(s.velocity+v)*cfg.dt/2
        sweep=s.position[:2]+np.linspace(0,1,10)[:,None]*(p-s.position[:2])
        if self.scene.raw(sweep).max()>cfg.raw_limit+1e-7:
            self.paused=True;self.status='simulation_paused_cost_boundary';return 0.
        w=s.yaw_rate+np.clip(-s.yaw_rate,-cfg.yaw_acceleration*cfg.dt,cfg.yaw_acceleration*cfg.dt)
        self.state=State(np.r_[p,s.position[2]],v,a,s.yaw+(s.yaw_rate+w)*cfg.dt/2,w)
        self.time+=cfg.dt
        return 0.

    def step(self,message):
        began=perf_counter();action=message.get('action','step')
        if action=='reset':self.reset()
        if action=='cancel':self.active=False;self.status='cancelled';self.controller.previous=None
        if 'goal' in message:self.set_goal(message['goal'],message['seq'])
        ms=0.;remaining=None
        if self.active:
            previous=self.state
            state,info=self.controller.solve(previous,self.goal,self.field)
            sweep=previous.position[:2]+np.linspace(0,1,10)[:,None]*(state.position[:2]-previous.position[:2])
            if info['status']=='braking_infeasible' or self.scene.raw(sweep).max()>self.cfg.raw_limit+1e-7:
                self.active=False;self.status='simulation_paused_invalid_step';self.paused=True
            else:
                self.state=state;self.time+=self.cfg.dt;self.predicted=info['predicted'];ms=info['total_ms']
                remaining=float(info['remaining']);self.status=info['status']
                if arrival_ready(state,self.goal,info['status'],self.cfg,final=True):self.dwell+=1
                else:self.dwell=0
                if remaining<self.best-.02:self.best=remaining;self.stale=0
                else:self.stale+=1
                if self.dwell>=round(self.cfg.dwell/self.cfg.dt):
                    self.active=False;self.status='goal_reached'
                elif self.stale>=80:
                    self.active=False;self.status='stalled_move_goal_to_replan'
        elif not self.paused:
            self.brake()
        s=self.state;c,z=np.cos(s.yaw),np.sin(s.yaw)
        command=np.r_[np.array([[c,z],[-z,c]])@s.velocity,s.yaw_rate]
        result=dict(position=s.position.tolist(),velocity=s.velocity.tolist(),acceleration=s.acceleration.tolist(),
            yaw=float(s.yaw),yaw_rate=float(s.yaw_rate),command=command.tolist(),
            goal=None if self.goal is None else self.goal.tolist(),goal_seq=self.seq,
            predicted=self.predicted.tolist(),virtual_time=self.time,status=self.status,
            active=self.active,paused=self.paused,remaining=remaining,compute_ms=ms,
            roundtrip_ms=1000*(perf_counter()-began),epoch=self.saved['epoch'])
        self.journal.write(json.dumps(result,allow_nan=False)+'\n')
        return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--start',type=float,nargs=3,required=True)
    a=p.parse_args();robot=VirtualRobot(a.folder,a.checkpoint,a.start)
    print(json.dumps(dict(ready=True,epoch=robot.saved['epoch'],start=a.start)),flush=True)
    for line in sys.stdin:
        try:result=robot.step(json.loads(line))
        except Exception as error:result=dict(error=str(error))
        print(json.dumps(result,allow_nan=False),flush=True)


if __name__=='__main__':main()
