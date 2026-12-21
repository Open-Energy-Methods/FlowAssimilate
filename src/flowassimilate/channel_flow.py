"""Unidirectional wall-bounded channel reference in SI units.

Solves du/dt = nu d²u/dy² + acceleration, no-slip walls, periodic x.
This is the exact unidirectional invariant subspace of incompressible NS,
not a general nonlinear two-dimensional channel solver.
"""
import numpy as np
from scipy.linalg import eigh_tridiagonal


class ChannelFlow:
    def __init__(self,nx,ny,length,height,nu,acceleration):
        if not isinstance(nx,int) or not isinstance(ny,int) or min(nx,ny)<3:
            raise ValueError("invalid grid")
        if not np.isfinite([length,height,nu,acceleration]).all() or min(length,height,nu)<=0:
            raise ValueError("invalid physical parameters")
        self.nx,self.ny=nx,ny
        self.length,self.height,self.nu,self.acceleration=length,height,nu,acceleration
        self.dx,self.dy=length/nx,height/ny
        self.y=(np.arange(ny)+.5)*self.dy
        # Cell-centered wall Dirichlet diffusion with odd ghost reflection.
        a=nu/self.dy**2
        diagonal=np.full(ny,-2*a)
        diagonal[[0,-1]]=-3*a
        self.eigenvalues,self.modes=eigh_tridiagonal(diagonal,np.full(ny-1,a))
        self.force_modal=self.modes.T@np.full(ny,acceleration)
        self.steady_modal=-self.force_modal/self.eigenvalues

    def steady(self):
        return self.modes@self.steady_modal

    def analytical_steady(self):
        return self.acceleration*self.y*(self.height-self.y)/(2*self.nu)

    def advance(self,u,duration):
        u=np.asarray(u,float)
        if u.shape!=(self.ny,) or not np.isfinite(u).all() or not np.isfinite(duration) or duration<0:
            raise ValueError("invalid initial profile or time")
        a=self.modes.T@u
        z=self.eigenvalues*duration
        return self.modes@(np.exp(z)*a+np.expm1(z)*self.force_modal/self.eigenvalues)

    def faces(self,u):
        """Compatible ChargeFlowBayes channel interface, right x and y faces."""
        u=np.asarray(u,float)
        if u.shape!=(self.ny,) or not np.isfinite(u).all():
            raise ValueError("invalid profile")
        return np.broadcast_to(u,(self.nx,self.ny)).copy(),np.zeros((self.nx,self.ny+1))

    def reconstruct(self,prior_mean,prior_cov,indices,observations,noise_cov):
        """Exact Gaussian profile update from sparse velocity observations."""
        from .hybrid import condition
        indices=np.asarray(indices)
        if indices.ndim!=1 or not np.issubdtype(indices.dtype,np.integer) or np.any(indices<0) or np.any(indices>=self.ny):
            raise ValueError("invalid sensor indices")
        H=np.eye(self.ny)[indices]
        return condition(np.asarray(prior_mean),np.asarray(prior_cov),H,np.asarray(observations),np.asarray(noise_cov))
