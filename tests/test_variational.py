import numpy as np
import pytest
from flowassimilate.variational import solve_window


@pytest.mark.parametrize("weak",[False,True])
def test_linear_gaussian_batch_posterior(weak):
    A=np.array([[.9,.2],[-.1,.8]])
    mean=np.array([.4,-.2])
    B=np.array([[.8,.12],[.12,.5]])
    Q=np.array([[.12,.02],[.02,.08]])
    H=np.array([[1.,.4]])
    R=np.array([[.15]])
    observations=[(H,np.array([.8]),R),None,(H,np.array([-.3]),R),
                  (H,np.array([.5]),R)]
    T=len(observations);d=len(mean)
    # Independent joint state Gaussian, formed by propagation of covariance.
    means=[mean]
    cov=np.zeros((T*d,T*d));cov[:d,:d]=B
    for t in range(1,T):
        means.append(A@means[-1])
        i=slice(t*d,(t+1)*d);j=slice((t-1)*d,t*d)
        cov[i,:t*d]=A@cov[j,:t*d]
        cov[:t*d,i]=cov[i,:t*d].T
        cov[i,i]=A@cov[j,j]@A.T+(Q if weak else 0.)
    obs_matrix=[];ys=[];rs=[]
    for t,a in enumerate(observations):
        if a is None:continue
        h,y,r=a
        row=np.zeros((len(y),T*d));row[:,t*d:(t+1)*d]=h
        obs_matrix.append(row);ys.extend(y);rs.extend(np.diag(r))
    G=np.concatenate(obs_matrix);prior=np.concatenate(means)
    target=prior+cov@G.T@np.linalg.solve(G@cov@G.T+np.diag(rs),np.array(ys)-G@prior)
    fit=solve_window(mean,B,lambda t,x:A@x,observations,
                     [Q]*(T-1) if weak else None)
    assert fit["success"],fit["message"]
    np.testing.assert_allclose(fit["states"].ravel(),target,rtol=1e-6,atol=1e-7)
    assert fit["cost"]<=fit["initial_cost"]
    assert fit["optimality"]<1e-6


def test_no_observation_recovers_prior():
    A=np.array([[.8,.1],[0.,.9]])
    m=np.array([1.,2.])
    fit=solve_window(m,np.eye(2),lambda t,x:A@x,[None]*4,[np.eye(2)]*3)
    np.testing.assert_allclose(fit["controls"],0.)
    np.testing.assert_allclose(fit["states"],[np.linalg.matrix_power(A,t)@m for t in range(4)])
    assert fit["success"]


def test_nonlinear_cost_reduction():
    m=np.array([.3])
    obs=[(np.ones((1,1)),np.array([a]),np.array([[.05]])) for a in (.8,.55,.4)]
    fit=solve_window(m,np.eye(1),lambda t,x:.8*x+.1*x*x,obs)
    assert fit["success"]
    assert fit["cost"]<fit["initial_cost"]
    np.testing.assert_allclose(fit["states"][1:],.8*fit["states"][:-1]+.1*fit["states"][:-1]**2)
