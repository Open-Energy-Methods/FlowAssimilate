"""Real Fourier state coordinates and deterministic ensemble transform filter."""
import numpy as np
from scipy.linalg import solve_triangular


class FourierState:
    """Independent real and imaginary vorticity coefficients, no mean mode.

    The real basis spans the strict dealiased coarse Fourier subspace.
    """
    def __init__(self,solver):
        self.solver=solver
        pairs=[(i,j) for i in solver.k for j in solver.k
               if (i>0 or (i==0 and j>0)) and solver.mask[i%solver.n,j%solver.n]]
        self.i,self.j=np.array(pairs).T
        self.ncoef=2*len(pairs)
        self.shell=np.repeat(np.maximum(abs(self.i),abs(self.j)),2)
        basis=self.unpack(np.eye(self.ncoef))
        u,v=solver.velocity(basis)
        self.H=np.stack((u,v),axis=-1).reshape(self.ncoef,-1).T

    def pack(self,w):
        z=w[...,self.i%self.solver.n,self.j%self.solver.n]
        return np.stack((z.real,z.imag),axis=-1).reshape(z.shape[:-1]+(self.ncoef,))

    def unpack(self,x):
        x=np.asarray(x)
        n=self.solver.n
        z=x[...,::2]+1j*x[...,1::2]
        w=np.zeros(x.shape[:-1]+(n,n),complex)
        w[...,self.i%n,self.j%n]=z
        w[...,-self.i%n,-self.j%n]=z.conjugate()
        return w

    def evolve(self,x,duration=.1,cap=.02):
        w,_=self.solver.advance(self.unpack(x),duration,cap)
        return self.pack(w)


def etkf(x,h,y,r,inflation=1.):
    """Deterministic symmetric ensemble transform, members along first axis.

    Inflation is a multiplicative factor on prior anomalies (not covariance).
    Returns analysis ensemble and normalized innovation squared per observation.
    """
    x=np.asarray(x,float);h=np.asarray(h,float);y=np.asarray(y,float);r=np.asarray(r,float)
    if len(x)<2 or inflation<=0:
        raise ValueError("at least two members and positive inflation")
    if len(y)==0:
        return x.copy(),None
    mean=x.mean(0)
    a=(x-mean)*inflation
    b=a@h.T/np.sqrt(len(x)-1)
    l=np.linalg.cholesky(r)
    z=solve_triangular(l,b.T,lower=True,check_finite=False).T
    e=solve_triangular(l,y-h@mean,lower=True,check_finite=False)
    c=np.eye(len(x))+z@z.T
    lam,u=np.linalg.eigh(c)
    if np.min(lam)<=0:
        raise ArithmeticError("nonpositive ensemble transform eigenvalue")
    w=u@((u.T@(z@e))/lam)
    m=mean+w@a/np.sqrt(len(x)-1)
    anomalies=(u*lam**-.5)@u.T@a
    # Remove roundoff drift in ensemble centering.
    analysis=m+anomalies-anomalies.mean(0)
    nis=float((e@e-(z@e)@w)/len(y))
    return analysis,nis


def gaussian_snapshot(var,h,y,r,field_h):
    """Exact zero-mean diagonal-prior Gaussian snapshot posterior."""
    ph=var[:,None]*h.T
    l=np.linalg.cholesky(h@ph+r)
    z=solve_triangular(l,y,lower=True,check_finite=False)
    mean=ph@solve_triangular(l.T,z,lower=False,check_finite=False)
    cross=field_h@ph
    q=solve_triangular(l,cross.T,lower=True,check_finite=False)
    v=(field_h**2)@var-np.sum(q*q,axis=0)
    if np.min(v)<-1e-8:
        raise ArithmeticError("negative snapshot variance")
    return mean,np.maximum(v,1e-12)


def isotropic_pairs(x):
    """Zero-mean diagonal second moments, equal real/imag variance per mode."""
    a=np.mean(np.asarray(x)**2,axis=0).reshape(-1,2).mean(axis=1)
    return np.repeat(a,2)
