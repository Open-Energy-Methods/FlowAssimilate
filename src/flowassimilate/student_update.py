"""Mean-field variational update for linear observations.

y = H x + d + e, x ~ N(m,P), d ~ N(0,C),
e_i | lambda_i ~ N(0,s_i^2/lambda_i),
lambda_i ~ Gamma(nu/2, rate=nu/2).
Independent channel scales; correlated Gaussian discrepancy is not downweighted.
The returned state moments are variational, not exact posterior moments.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from .hybrid import condition, symmetric


def student_condition(mean,p,h,y,measurement_var,discrepancy,nu=4.,max_iter=100,tol=1e-7):
    mean,p,h,y,v,C=map(lambda a:np.asarray(a,float),
                      (mean,p,h,y,measurement_var,discrepancy))
    q=len(y)
    if q==0:raise ValueError("empty observations")
    if v.shape!=(q,) or C.shape!=(q,q) or np.any(v<=0) or not np.isfinite(v).all():
        raise ValueError("invalid noise parameters")
    if not np.isfinite(nu) or nu<=2 or max_iter<1 or tol<=0:
        raise ValueError("invalid iteration or degrees of freedom")
    if not np.isfinite(C).all() or not np.allclose(C,C.T) or np.linalg.eigvalsh(C).min()<-1e-10*max(1.,np.linalg.norm(C)):
        raise ValueError("invalid discrepancy covariance")
    # Match marginal measurement variance, not Student-t scale.
    scale=v*(nu-2)/nu
    A=symmetric(h@p@h.T+C)
    innovation=y-h@mean
    weight=np.ones(q)
    def latent(w):
        R=np.diag(scale/w)
        L=cho_factor(symmetric(A+R),lower=True)
        mu=A@cho_solve(L,innovation)
        cov=symmetric(A-A@cho_solve(L,A))
        residual=(innovation-mu)**2+np.maximum(np.diag(cov),0.)
        return (nu+1)/(nu+residual/scale)
    converged=False
    for iteration in range(1,max_iter+1):
        next_weight=latent(weight)
        error=np.max(abs(next_weight-weight)/np.maximum(weight,1e-12))
        weight=next_weight
        if error<tol:
            converged=True
            break
    m,post,nis=condition(mean,p,h,y,C+np.diag(scale/weight))
    return m,post,dict(weights=weight.tolist(),iterations=iteration,converged=converged,
                       effective_nis=nis,fixed_point_error=float(error))
