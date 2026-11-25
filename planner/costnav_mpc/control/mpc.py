"""Continuous acceleration MPC using learned fields and a native goal-distance field."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
import torch
from torch.nn import functional as F

from planner.costnav_mpc.control.braking import BrakingQP
from planner.costnav_mpc.configs.defaults import Config
from planner.costnav_mpc.geometry.fields import GoalField


class Interpolated(torch.autograd.Function):
    @staticmethod
    def forward(ctx,position,field):
        value,gradient=field.query(position.detach().numpy())
        ctx.save_for_backward(torch.as_tensor(gradient,dtype=position.dtype))
        return torch.as_tensor(value,dtype=position.dtype)

    @staticmethod
    def backward(ctx,derivative):
        gradient,=ctx.saved_tensors
        return derivative[:,None]*gradient,None


@dataclass
class State:
    position:np.ndarray
    velocity:np.ndarray
    acceleration:np.ndarray
    yaw:float=0.
    yaw_rate:float=0.


class CostMPC:
    def __init__(self,model,scene,*,cfg=Config()):
        self.model=model.cpu().eval()
        for parameter in model.parameters(): parameter.requires_grad_(False)
        self.scene=scene
        self.cfg=cfg
        self.previous=None
        self.braking=BrakingQP(cfg)
        n=cfg.horizon
        self.L=np.tril(np.ones((n,n)))
        self.V=cfg.dt*self.L
        self.P=cfg.dt**2*(self.L@self.L-.5*self.L)
        self.change=np.eye(n)-np.eye(n,k=-1)
        self.raw_field=GoalField(scene.cost,scene.origin,cfg.resolution,np.zeros(3),0.)

    def solve(self,state,goal,field):
        started=perf_counter()
        cfg,n=self.cfg,self.cfg.horizon
        if np.linalg.norm(state.position[:2]-goal[:2])<=cfg.position_tolerance:
            profile=self.braking.solve(state.velocity,state.acceleration)
            if profile is not None:
                positions=state.position[:2]+profile['offsets']
                stays=(np.linalg.norm(positions-goal[:2],axis=1).max()<=cfg.position_tolerance+1e-6 and
                       self.scene.raw(positions).max()<=cfg.raw_limit+1e-7)
                if stays:
                    velocity=profile['velocity'][1]
                    acceleration=profile['acceleration'][0]
                    omega=state.yaw_rate+np.clip(-state.yaw_rate,-cfg.yaw_acceleration*cfg.dt,cfg.yaw_acceleration*cfg.dt)
                    settled=(np.linalg.norm(state.velocity)<1e-5 and np.linalg.norm(state.acceleration)<1e-4 and abs(omega)<1e-6)
                    if settled:
                        velocity=np.zeros(2); acceleration=np.zeros(2); omega=0.
                    position=state.position[:2]+(state.velocity+velocity)*cfg.dt/2
                    c,s=np.cos(state.yaw),np.sin(state.yaw)
                    command=np.r_[np.array([[c,s],[-s,c]])@velocity,omega]
                    self.previous=None
                    return State(np.r_[position,state.position[2]],velocity,acceleration,
                        state.yaw+(state.yaw_rate+omega)*cfg.dt/2,omega),dict(
                        status='hold' if settled else 'goal_braking',command=command,
                        predicted=np.c_[positions,np.full(len(positions),state.position[2])],
                        remaining=float(field.query([position])[0][0]),encode_ms=0.,
                        total_ms=1000*(perf_counter()-started),objective_evaluations=0,
                        solver_message='zero-velocity terminal braking')
        # Kinematic integration and the exact goal field use float64. Only the
        # learned field is queried in its checkpoint's float32 precision.
        dtype=torch.float64
        patch=torch.from_numpy(self.scene.patch(state.position)[None])
        with torch.no_grad(): encoded=self.model.encode(patch)
        encode_ms=(perf_counter()-started)*1000
        current=float(field.query([state.position[:2]])[0][0])
        _,goal_gradient=field.query([state.position[:2]])
        forward=-goal_gradient[0]
        desired_yaw=(np.arctan2(forward[1],forward[0]) if np.linalg.norm(forward)>.05 else state.yaw)
        desired_yaw=state.yaw+(desired_yaw-state.yaw+np.pi)%(2*np.pi)-np.pi
        if np.linalg.norm(goal[:2]-state.position[:2])<.2: desired_yaw=state.yaw
        base_position=state.position[:2]+np.arange(1,n+1)[:,None]*cfg.dt*state.velocity
        tV=torch.tensor(self.V,dtype=dtype); tP=torch.tensor(self.P,dtype=dtype)
        tv=torch.tensor(state.velocity,dtype=dtype); tp=torch.tensor(base_position,dtype=dtype)
        ta=torch.tensor(state.acceleration,dtype=dtype)
        origin=torch.tensor(state.position[:2],dtype=dtype)
        evaluations=0

        def objective(flat):
            nonlocal evaluations
            evaluations+=1
            u=torch.tensor(flat.reshape(n,3),dtype=dtype,requires_grad=True)
            v=tv+tV@u[:,:2]
            p=tp+tP@u[:,:2]
            accprev=torch.cat((ta[None],u[:-1,:2]))
            jerk=(u[:,:2]-accprev)/cfg.dt
            geodesic=Interpolated.apply(p,field)
            query=torch.cat((p-origin,torch.zeros((n,1))),dim=1)[None]
            d,c=self.model.query(encoded,query.float())
            barrier=F.softplus((.03-d)/.05).square().clamp(max=100.)
            omega=state.yaw_rate+tV@u[:,2]
            angles=torch.tensor(state.yaw+np.arange(1,n+1)*cfg.dt*state.yaw_rate,dtype=dtype)+tP@u[:,2]
            raw=Interpolated.apply(p,self.raw_field)
            loss=(geodesic.mean()+2*geodesic[-1]+2*c.mean()+
                  .15*barrier.mean()+10*F.relu(raw-cfg.raw_limit).square().mean()+
                  .03*u[:,:2].square().mean()+.002*jerk.square().mean()+
                  .05*(angles-desired_yaw).square().mean()+.01*omega.square().mean()+
                  .005*u[:,2].square().mean())
            if current<1.2:
                loss+=.5*v[-1].square().sum()+.2*(p[-1]-torch.tensor(goal[:2],dtype=dtype)).square().sum()
            gradient=torch.autograd.grad(loss,u)[0]
            return float(loss.detach()),gradient.detach().numpy().astype(float).ravel()

        def rollout(flat):
            u=flat.reshape(n,3)
            velocity=state.velocity+self.V@u[:,:2]
            position=base_position+self.P@u[:,:2]
            omega=state.yaw_rate+self.V@u[:,2]
            return u,position,velocity,omega

        def constraints(flat):
            u,p,v,w=rollout(flat)
            jerk=(self.change@u[:,:2]-np.vstack((state.acceleration,np.zeros((n-1,2)))))/cfg.dt
            raw,_=self.raw_field.query(p)
            return np.r_[cfg.speed**2-(v*v).sum(1),cfg.acceleration**2-(u[:,:2]**2).sum(1),
                cfg.jerk**2-(jerk*jerk).sum(1),cfg.yaw_rate-w,cfg.yaw_rate+w,cfg.raw_limit-raw]

        def constraint_jac(flat):
            u,p,v,w=rollout(flat)
            answer=np.zeros((6*n,3*n))
            _,raw_gradient=self.raw_field.query(p)
            jerk=(self.change@u[:,:2]-np.vstack((state.acceleration,np.zeros((n-1,2)))))/cfg.dt
            for dim in range(2):
                answer[:n,dim::3]=-2*v[:,dim,None]*self.V
                answer[n:2*n,dim::3]=-2*u[:,dim,None]*np.eye(n)
                answer[2*n:3*n,dim::3]=-2*jerk[:,dim,None]*self.change/cfg.dt
                answer[5*n:6*n,dim::3]=-raw_gradient[:,dim,None]*self.P
            answer[3*n:4*n,2::3]=-self.V; answer[4*n:5*n,2::3]=self.V
            return answer

        initial=np.zeros((n,3)) if self.previous is None else np.vstack((self.previous[1:],self.previous[-1]))
        bounds=[(-cfg.acceleration,cfg.acceleration),(-cfg.acceleration,cfg.acceleration),
                (-cfg.yaw_acceleration,cfg.yaw_acceleration)]*n
        candidates=[]
        for terminal in ([True,False] if current<1.2 else [False]):
            conditions=[dict(type='ineq',fun=constraints,jac=constraint_jac)]
            if terminal:
                def equality(flat): return np.r_[rollout(flat)[2][-1],rollout(flat)[3][-1]]
                jac=np.zeros((3,3*n)); jac[0,0::3]=self.V[-1]; jac[1,1::3]=self.V[-1]; jac[2,2::3]=self.V[-1]
                conditions.append(dict(type='eq',fun=equality,jac=lambda _:jac))
                def terminal_ball(flat):
                    delta=rollout(flat)[1][-1]-goal[:2]
                    return cfg.position_tolerance**2*.64-delta@delta
                def terminal_jac(flat):
                    delta=rollout(flat)[1][-1]-goal[:2]
                    gradient=np.zeros(3*n)
                    gradient[0::3]=-2*delta[0]*self.P[-1]; gradient[1::3]=-2*delta[1]*self.P[-1]
                    return gradient
                conditions.append(dict(type='ineq',fun=terminal_ball,jac=terminal_jac))
            result=minimize(objective,initial.ravel(),jac=True,method='SLSQP',bounds=bounds,
                constraints=conditions,options={'maxiter':60,'ftol':1e-4})
            if constraints(result.x).min()<-1e-5:
                target=result.x.copy()
                def projection(flat):
                    delta=flat-target
                    return .5*delta@delta,delta
                restored=minimize(projection,target,jac=True,method='SLSQP',bounds=bounds,
                    constraints=conditions,options={'maxiter':40,'ftol':1e-9})
                if constraints(restored.x).min()>=-1e-5:
                    result.x=restored.x
                    result.fun=objective(result.x)[0]
                    result.message=str(result.message)+'; feasibility projection'
            u,p,v,w=rollout(result.x)
            violation=float(max(0.,-constraints(result.x).min()))
            line=np.vstack((state.position[:2],p))
            swept=np.concatenate([a+np.linspace(0,1,max(2,int(np.ceil(np.linalg.norm(b-a)/.025))+1))[:,None]*(b-a)
                                  for a,b in zip(line[:-1],line[1:])])
            raw_max=float(self.scene.raw(swept).max())
            terminal_ok=(not terminal or (np.linalg.norm(v[-1])<=1e-3 and abs(w[-1])<=1e-3 and
                         np.linalg.norm(p[-1]-goal[:2])<=cfg.position_tolerance*.8+1e-3))
            # SLSQP can exhaust its iteration budget on the float32 learned
            # field. A finite feasible iterate is executable without claiming
            # convergence. All kinematic, terminal and swept-cost checks apply.
            if np.isfinite(result.fun) and violation<1e-3 and terminal_ok and raw_max<=cfg.raw_limit+1e-7:
                candidates.append((u,p,v,w,result,terminal))
                break
        status='optimized'
        if candidates:
            u,p,v,w,result,terminal=candidates[0]
            self.previous=u.copy()
            a=u[0,:2]
            next_velocity=v[0]
            yaw_rate=w[0]
            position=p[0]
            predicted=np.c_[p,np.full(n,state.position[2])]
            solver_message=str(result.message)
            status='optimized' if result.success else 'optimized_feasible_limit'
        else:
            profile=self.braking.solve(state.velocity,state.acceleration)
            a=profile['acceleration'][0] if profile is not None else state.acceleration*(1.-min(1.,cfg.jerk*cfg.dt/max(np.linalg.norm(state.acceleration),1e-9)))
            next_velocity=state.velocity+a*cfg.dt
            position=state.position[:2]+(state.velocity+next_velocity)*cfg.dt/2
            yaw_rate=state.yaw_rate+np.clip(-state.yaw_rate,-cfg.yaw_acceleration*cfg.dt,cfg.yaw_acceleration*cfg.dt)
            predicted=np.c_[np.vstack((state.position[:2],position)),np.full(2,state.position[2])]
            self.previous=None
            status='braking_fallback' if profile is not None else 'braking_infeasible'
            solver_message=str(result.message)
        c,s=np.cos(state.yaw),np.sin(state.yaw)
        command=np.r_[np.array([[c,s],[-s,c]])@next_velocity,yaw_rate]
        next_state=State(np.r_[position,state.position[2]],next_velocity,a,
                         state.yaw+(state.yaw_rate+yaw_rate)*cfg.dt/2,yaw_rate)
        return next_state,dict(status=status,command=command,predicted=predicted,
            remaining=current,encode_ms=encode_ms,total_ms=1000*(perf_counter()-started),
            objective_evaluations=evaluations,solver_message=solver_message,
            solver_constraint_violation=violation,solver_swept_cost=raw_max)
