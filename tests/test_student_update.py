import numpy as np
from scipy.integrate import quad
from scipy.stats import norm,t
from flowassimilate.student_update import student_condition
from flowassimilate.hybrid import condition


def test_gaussian_limit():
    m=np.zeros(2);p=np.array([[1.,.2],[.2,2.]])
    h=np.eye(2);y=np.array([.3,-1.]);v=np.array([.4,.7])
    C=np.array([[.2,.1],[.1,.3]])
    a,b,_=condition(m,p,h,y,C+np.diag(v))
    x,q,d=student_condition(m,p,h,y,v,C,nu=1e7)
    assert d["converged"]
    np.testing.assert_allclose(x,a,rtol=1e-5,atol=1e-6)
    np.testing.assert_allclose(q,b,rtol=1e-5,atol=1e-6)


def test_outlier_reliability():
    m=np.zeros(2);p=np.eye(2);h=np.eye(2);y=np.array([.2,20.])
    v=np.ones(2);C=np.zeros((2,2))
    a,b,d=student_condition(m,p,h,y,v,C)
    assert d["converged"]
    assert d["weights"][1]<.02
    assert abs(a[1])<1.
    assert np.linalg.eigvalsh(b).min()>0


def test_scalar_quadrature():
    # Matched marginal noise variance: t scale sqrt((nu-2)/nu).
    for y in (0.,.5,2.,8.):
        def density(x):return norm.pdf(x)*t.pdf(y-x,4,scale=np.sqrt(.5))
        z=quad(density,-np.inf,np.inf,epsabs=1e-13)[0]
        exact=quad(lambda x:x*density(x),-np.inf,np.inf,epsabs=1e-13)[0]/z
        var=quad(lambda x:(x-exact)**2*density(x),-np.inf,np.inf,epsabs=1e-13)[0]/z
        a,b,d=student_condition(np.zeros(1),np.eye(1),np.eye(1),np.array([y]),np.ones(1),np.zeros((1,1)))
        assert d["converged"]
        # Preliminary approximation guardrails, not exact posterior equality.
        assert abs(a[0]-exact)<.35,(y,a,exact)
        assert abs(b[0,0]-var)<.35,(y,b,var)


def test_correlated_discrepancy_preserved():
    C=np.array([[2.,.8],[.8,1.]])
    m=np.zeros(2);p=np.eye(2);h=np.eye(2);y=np.array([.1,10.])
    a,b,d=student_condition(m,p,h,y,np.ones(2),C)
    x,q,_=condition(m,p,h,y,C+np.diag(.5/np.array(d["weights"])))
    np.testing.assert_allclose(a,x)
    np.testing.assert_allclose(b,q)
