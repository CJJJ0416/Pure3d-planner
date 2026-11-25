"""Numerical zero-speed settling and jerk-limited MPC fallback. No training labels."""
import numpy as np
import osqp
from scipy import sparse

from planner.mppi_planner.mppi_opt.config import Config


class BrakingQP:
    def __init__(self,cfg=Config(),steps=40):
        self.cfg=cfg
        self.n=steps
        n=steps
        self.sum=np.kron(np.tril(np.ones((n,n)))*cfg.dt,np.eye(2))
        self.change=np.kron(np.eye(n)-np.eye(n,k=-1),np.eye(2))
        theta=np.arange(8)*np.pi/4
        normals=np.c_[np.cos(theta),np.sin(theta)]
        self.projection=sparse.kron(sparse.eye(n),normals,format='csc')
        self.vprojection=self.projection@self.sum
        self.jprojection=self.projection@self.change
        self.matrix=sparse.vstack((self.projection,self.vprojection,self.jprojection,
            sparse.csc_matrix(self.sum[-2:]),sparse.eye(2*n,format='csc')[-2:]),format='csc')
        quadratic=self.sum.T@self.sum+.01*np.eye(2*n)+.01*self.change.T@self.change
        self.solver=osqp.OSQP()
        self.solver.setup(P=sparse.csc_matrix(2*quadratic),q=np.zeros(2*n),A=self.matrix,
            l=np.full(self.matrix.shape[0],-1.),u=np.full(self.matrix.shape[0],1.),
            verbose=False,eps_abs=1e-6,eps_rel=1e-6,max_iter=10000,polishing=True)

    def solve(self,velocity,previous_acceleration=(0.,0.)):
        velocity=np.asarray(velocity,dtype=float)
        previous=np.asarray(previous_acceleration,dtype=float)
        cfg,n=self.cfg,self.n
        base=np.tile(velocity,n)
        initial=np.r_[previous,np.zeros(2*(n-1))]
        cosine=np.cos(np.pi/8)
        # Component-wise support bounds of an inscribed regular octagon.
        initial_projection=self.projection@base
        cap=np.maximum(cfg.speed*cosine,np.abs(initial_projection))
        vmax=cap-initial_projection
        vmin=-cap-initial_projection
        jbase=self.projection@initial
        upper=np.r_[np.full(8*n,cfg.acceleration*cosine),vmax,
            jbase+cfg.jerk*cfg.dt*cosine,-velocity,np.zeros(2)]
        lower=np.r_[np.full(8*n,-cfg.acceleration*cosine),vmin,
            jbase-cfg.jerk*cfg.dt*cosine,-velocity,np.zeros(2)]
        self.solver.update(q=2*self.sum.T@base,l=lower,u=upper)
        result=self.solver.solve(raise_error=False)
        if result.info.status_val not in (1,2):
            return None
        acceleration=result.x.reshape(n,2)
        velocities=np.vstack((velocity,velocity+(self.sum@result.x).reshape(n,2)))
        offsets=np.vstack((np.zeros(2),np.cumsum((velocities[:-1]+velocities[1:])*cfg.dt/2,axis=0)))
        return dict(velocity=velocities,acceleration=acceleration,offsets=offsets)
