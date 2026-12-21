import numpy as np
from flowassimilate.hybrid import simplex,points,moments,blend,condition,marginal_variance,forecast
from flowassimilate.calibration import choose,digest,TRAIN,VALIDATION,TEST
from flowassimilate.ensemble import FourierState
from flowassimilate.navier_stokes import PeriodicNS


def test_simplex_reconstructs_full_rank_moments():
    rng=np.random.default_rng(42);d=7
    a=rng.normal(size=(d,d));p=a@a.T;m=rng.normal(size=d)
    z=simplex(d)
    np.testing.assert_allclose(z.mean(0),0,atol=1e-14)
    np.testing.assert_allclose(z.T@z/len(z),np.eye(d),atol=1e-14)
    m2,p2=moments(points(m,p,z))
    np.testing.assert_allclose(m2,m,atol=1e-12)
    np.testing.assert_allclose(p2,p,atol=1e-10)


def test_gaussian_conditioning_and_no_data():
    rng=np.random.default_rng(43)
    a=rng.normal(size=(6,6));p=a@a.T;m=rng.normal(size=6)
    h=rng.normal(size=(3,6));r=np.eye(3)*.2;y=rng.normal(size=3)
    ma,pa,nis=condition(m,p,h,y,r)
    expected=np.linalg.inv(np.linalg.inv(p)+h.T@np.linalg.solve(r,h))
    np.testing.assert_allclose(pa,expected,atol=1e-11)
    np.testing.assert_allclose(ma,expected@(np.linalg.solve(p,m)+h.T@np.linalg.solve(r,y)),atol=1e-11)
    np.testing.assert_allclose(marginal_variance(h,pa),np.diag(h@pa@h.T))
    assert nis>=0
    m0,p0,_=condition(m,p,h[:0],y[:0],r[:0,:0])
    np.testing.assert_array_equal(m0,m);np.testing.assert_array_equal(p0,p)


def test_psd_blend_and_rank():
    p=np.ones((5,5));v=np.arange(1,6.);q=v*.1
    x=blend(p,v,q,.1,1.)
    assert np.min(np.linalg.eigvalsh(x))>0
    np.testing.assert_allclose(x,.9*p+np.diag(.1*v+q))


def test_nonlinear_forecast_retains_constraints():
    state=FourierState(PeriodicNS(12,.01));d=state.ncoef
    z=simplex(d);m=np.zeros(d);p=np.eye(d)*1e-4
    ma,pa=forecast(state,m,p,z,np.diag(p),np.zeros(d),.05,0.)
    assert np.min(np.linalg.eigvalsh(pa))>=-1e-12
    w=state.unpack(ma)
    assert w[0,0]==0 and np.max(abs(w[~state.solver.mask]))==0
    assert state.solver.divergence_rms(w)<1e-12
    mb,pb=forecast(state,m,p,z,np.diag(p),np.zeros(d),.05,0.)
    np.testing.assert_allclose(ma,mb,atol=1e-14);np.testing.assert_allclose(pa,pb,atol=1e-14)


def test_locked_selection_guardrail_and_split():
    a=dict(alpha=.05,gamma=0.,mean_nlpd=.2,eligible=True)
    b=dict(alpha=.1,gamma=1.,mean_nlpd=.1,eligible=False)
    assert choose([a,b])==(a,True)
    assert choose([b])==(b,False)
    assert len(set(TRAIN+VALIDATION+TEST))==len(TRAIN+VALIDATION+TEST)
    assert digest({"a":1,"b":2})==digest({"b":2,"a":1})
