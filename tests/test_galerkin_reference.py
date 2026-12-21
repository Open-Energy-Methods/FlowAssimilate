import numpy as np
import pytest
from flowassimilate.navier_stokes import PeriodicNS
from flowassimilate.galerkin_reference import GalerkinReference


def setup(seed,nu):
    s=PeriodicNS(12,nu)
    ref=GalerkinReference(3,nu)
    w=s.project(s.fft(np.random.default_rng(seed).normal(size=(12,12))))
    ix=tuple((ref.modes%12).T)
    return s,ref,w,ix


@pytest.mark.parametrize("seed",range(8))
@pytest.mark.parametrize("nu",[0.,.01,.1])
def test_rhs(seed,nu):
    s,r,w,ix=setup(seed,nu)
    a=r.rhs(0,w[ix])
    b=s.rhs(w)[ix]
    np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-12)
    z=r.nonlinear(w[ix])
    assert abs(np.vdot(w[ix],z).real)<1e-12
    assert abs(np.vdot(w[ix]/r.k2,z).real)<1e-12
    np.testing.assert_allclose(s.invariants(w),r.invariants(w[ix]),rtol=1e-12)


@pytest.mark.parametrize("seed",[17,31,53])
def test_temporal_order(seed):
    s,r,w,ix=setup(seed,.05)
    target=r.advance(w[ix],.8,rtol=2e-13,atol=2e-15)
    errors=[]
    for count in (4,8,16,32):
        a=w.copy()
        for _ in range(count):
            a=s.step(a,.8/count)
        errors.append(np.linalg.norm(a[ix]-target))
    order=np.log2(np.array(errors[:-1])/errors[1:])
    assert np.all(order>3.7), (errors,order)
    assert errors[-1]/np.linalg.norm(target)<1e-6


def test_forced_budget():
    _,r,w,ix=setup(71,.02)
    a=w[ix]
    f=np.zeros_like(a)
    for k in [(1,1),(-1,-1)]:
        f[np.flatnonzero(np.all(r.modes==k,axis=1))[0]]=.1
    z=r.rhs(0,a,lambda t:f)
    e,ens,p=r.invariants(a)
    np.testing.assert_allclose(np.vdot(a/r.k2,z).real,
        np.vdot(a/r.k2,f).real-2*r.nu*ens,atol=1e-12)
    np.testing.assert_allclose(np.vdot(a,z).real,
        np.vdot(a,f).real-2*r.nu*p,atol=1e-12)
