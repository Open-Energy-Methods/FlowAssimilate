"""Full-rank Gaussian moment filter in the dealiased real Fourier basis."""
import numpy as np
from scipy.linalg import helmert, solve_triangular


def simplex(d,seed=20261216):
    """d+1 deterministic points with zero mean and unit population covariance.

    Fixed seeded orthogonal rotation avoids alignment with coordinate axes.
    This is moment quadrature, not an exact integration of nonlinear dynamics.
    """
    if d<1:
        raise ValueError("positive dimension required")
    rng=np.random.default_rng(seed)
    q,r=np.linalg.qr(rng.standard_normal((d,d)))
    q=q*np.where(np.diag(r)>=0,1.,-1.)
    return np.sqrt(d+1)*helmert(d+1,full=False).T@q


def symmetric(p):
    return .5*(p+p.T)


def points(mean,p,z):
    """Represent PSD covariance with roundoff-scale diagonal regularization."""
    p=symmetric(p)
    scale=max(float(np.max(np.diag(p))),1e-12)
    l=np.linalg.cholesky(p+np.eye(len(mean))*scale*1e-12)
    return mean+z@l.T


def moments(x):
    m=np.mean(x,axis=0)
    a=x-m
    return m,symmetric(a.T@a/len(x))


def blend(p,var,q,alpha,gamma):
    """Shrink dynamic covariance toward training marginal spectral covariance."""
    if not 0<=alpha<=1 or gamma<0 or np.any(var<0) or np.any(q<0):
        raise ValueError("invalid covariance blend")
    return symmetric((1-alpha)*p+np.diag(alpha*var+gamma*q))


def condition(mean,p,h,y,r):
    """Exact linear Gaussian conditioning of an approximate forecast moment pair."""
    if len(y)==0:
        return mean.copy(),p.copy(),None
    ph=p@h.T
    l=np.linalg.cholesky(symmetric(h@ph+r))
    z=solve_triangular(l,y-h@mean,lower=True,check_finite=False)
    w=solve_triangular(l,ph.T,lower=True,check_finite=False)
    m=mean+w.T@z
    a=symmetric(p-w.T@w)
    if np.min(np.diag(a))<-1e-10:
        raise ArithmeticError("negative posterior variance")
    return m,a,float(z@z/len(y))


def marginal_variance(h,p):
    v=np.einsum("ij,ij->i",h@p,h)
    if np.min(v)<-1e-9:
        raise ArithmeticError("negative field variance")
    return np.maximum(v,0.)


def forecast(state,mean,p,z,var,q,alpha,gamma):
    """Nonlinear propagation of deterministic full-moment simplex points."""
    x=points(mean,p,z)
    m,dyn=moments(state.evolve(x))
    return m,blend(dyn,var,q,alpha,gamma)
