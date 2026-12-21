import numpy as np
from scipy.special import ndtr
from flowassimilate.hierarchical import (STATES,hyperprior,weights,quantiles,mixture_cdf,mixture_metrics,
    component_bank,kernels,run)
from flowassimilate.discrepancy import geometry,combine,posterior


def test_priors_and_evidence():
    for p in (hyperprior(),hyperprior(1.)):
        assert np.all(p>0)
        np.testing.assert_allclose(p.sum(),1)
        np.testing.assert_allclose(weights(np.zeros(len(p)),p,np.arange(len(p))),p)
    w=weights(np.array([1000.,0.]),np.array([.5,.5]),np.array([0,1]))
    np.testing.assert_allclose(w,[1,0])


def test_single_gaussian_and_bimodal_quantiles():
    m=np.array([[0.]])
    v=np.array([[1.]])
    w=np.array([1.])
    np.testing.assert_allclose(quantiles(m,v,w).ravel(),[-1.64485363,1.64485363],atol=2e-6)
    m=np.array([[-3.],[3.]])
    v=np.ones_like(m)
    w=np.array([.5,.5])
    q=quantiles(m,v,w)
    np.testing.assert_allclose([mixture_cdf(x,m,v,w)[0] for x in q],[.05,.95],atol=1e-6)
    assert q[1,0]>4.2
    assert np.isfinite(mixture_metrics(np.array([3.]),m,v,w)['nlpd'])


def test_bank_agrees_with_existing_conditioner():
    _,g=geometry()
    obs=np.arange(8);test=np.arange(8,40);y=np.arange(8)/4
    m,v,_,_,_=component_bank(kernels(g,obs,test),y,(.15,))
    i=STATES.index(('A',1.,1.,0.))
    ref,var,_,_=posterior(*combine(g['low'],g['high'],1.),obs,test,y,.15)
    np.testing.assert_allclose(m[i],ref,atol=1e-10)
    np.testing.assert_allclose(v[i],var,atol=1e-10)


def test_smoke_and_no_noise_oracle_in_bank():
    a=run(ntrain=2,trials=1,repeats=1,budgets=(4,))
    assert len(a['records'])==7*7
    assert len(a['diagnostics'])==7*3
    for d in a['diagnostics']:
        np.testing.assert_allclose(sum(d[k] for k in ('A','B','mixed','absent')),1)
        assert .05-1e-12<=d['noise_mean']<=.30+1e-12
    for r in a['records']:
        assert 0<=r['coverage90']<=1
        assert np.isfinite(r['nlpd'])
