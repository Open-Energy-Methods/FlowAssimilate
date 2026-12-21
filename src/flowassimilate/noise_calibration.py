"""Measurement covariance from independent replicate differences.

For independent replicate errors e1,e2 with common covariance R,
(e1-e2)/sqrt(2) has covariance R, without access to the latent signal.
Replicates must share the same signal and have independent errors.
"""
import numpy as np


def calibration_differences(first,second):
    a,b=np.asarray(first,float),np.asarray(second,float)
    if a.ndim!=2 or a.shape!=b.shape or a.shape[0]<3 or a.shape[1]<2:
        raise ValueError("matching replicate matrices required")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("nonfinite calibration")
    return (a-b)/np.sqrt(2.)


def estimate_covariance(samples,method="structured",shrinkage=.5):
    """Fixed shrinkage; no held-out tuning. Positive definite by construction.

    Structured target is compound symmetry with a common marginal variance.
    Robust mode uses radial winsorization; it is a scatter estimate, not an
    unbiased covariance estimator for arbitrary heavy-tailed distributions.
    """
    x=np.asarray(samples,float)
    if x.ndim!=2 or min(x.shape)<2 or not np.isfinite(x).all():
        raise ValueError("invalid calibration samples")
    if not 0<shrinkage<=1: raise ValueError("shrinkage must be in (0,1]")
    n,p=x.shape
    if n<3: raise ValueError("at least three samples required")
    if method=="robust":
        x=x-np.median(x,axis=0)
        scale=np.maximum(1.4826*np.median(abs(x),axis=0),1e-12)
        radius=np.sqrt(np.mean((x/scale)**2,axis=1))
        x=x*np.minimum(1.,3./np.maximum(radius,1e-12))[:,None]
    elif method not in ("structured","diagonal"):
        raise ValueError("unknown estimator")
    x=x-x.mean(axis=0)
    S=x.T@x/(n-1)
    v=max(float(np.trace(S)/p),1e-24)
    if method=="diagonal":
        return np.diag(np.maximum(np.diag(S),v*1e-6))
    rho=(np.sum(S)-np.trace(S))/(p*(p-1)*v)
    rho=float(np.clip(rho,-.95/(p-1),.95))
    target=v*((1-rho)*np.eye(p)+rho*np.ones((p,p)))
    return (1-shrinkage)*S+shrinkage*target+v*1e-8*np.eye(p)
