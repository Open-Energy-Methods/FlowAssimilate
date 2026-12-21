"""Windowed Gaussian MAP assimilation with explicit residual Jacobians.

Strong constraint optimizes initial state; weak constraint also optimizes
additive model errors. Transition Jacobians are centered finite differences,
not an adjoint. Small-dimensional reference comparator.
"""
import numpy as np
from scipy.linalg import cholesky,solve_triangular
from scipy.optimize import least_squares


def solve_window(mean,cov,transition,observations,process_cov=None,*,max_nfev=100):
    """observations: sequence of (H,y,R) or None; transition(t,x)->x_next."""
    mean=np.asarray(mean,float); d=len(mean); T=len(observations)
    if T<1 or d<1: raise ValueError("empty window")
    B=cholesky(cov,lower=True)
    weak=process_cov is not None
    Q=[cholesky(q,lower=True) for q in process_cov] if weak else []
    if weak and len(Q)!=T-1:raise ValueError("process covariance length mismatch")
    obs=[None if a is None else (np.asarray(a[0]),np.asarray(a[1]),cholesky(a[2],lower=True)) for a in observations]
    n=d*T if weak else d
    def states(v):
        x=[mean+B@v[:d]]
        for t in range(T-1):
            a=np.asarray(transition(t,x[-1]))
            if weak:a=a+Q[t]@v[(t+1)*d:(t+2)*d]
            x.append(a)
        return np.array(x)
    def residual(v):
        x=states(v)
        parts=[v]
        for a,b in zip(obs,x):
            if a is not None:
                H,y,L=a
                parts.append(solve_triangular(L,H@b-y,lower=True))
        return np.concatenate(parts)
    initial=np.zeros(n)
    fit=least_squares(residual,initial,jac="3-point",method="trf",
                      max_nfev=max_nfev,ftol=1e-10,xtol=1e-10,gtol=1e-10)
    return dict(states=states(fit.x),controls=fit.x,cost=float(fit.cost),
                initial_cost=float(.5*np.dot(residual(initial),residual(initial))),
                success=bool(fit.success),status=int(fit.status),nfev=int(fit.nfev),
                njev=int(fit.njev or 0),optimality=float(fit.optimality),
                message=str(fit.message),weak_constraint=weak)
