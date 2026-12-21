import numpy as np
from flowassimilate.navier_stokes import PeriodicNS,taylor_green
from flowassimilate.ensemble import FourierState,etkf,gaussian_snapshot,isotropic_pairs
from flowassimilate.sequential import observation_covariance,run


def test_linear_gaussian_etkf():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(20,5));h=rng.normal(size=(3,5));y=rng.normal(size=3)
    r=np.diag([.2,.3,.4])
    a,nis=etkf(x,h,y,r)
    p=np.cov(x,rowvar=False);m=x.mean(0)
    k=np.linalg.solve(h@p@h.T+r,h@p).T
    np.testing.assert_allclose(a.mean(0),m+k@(y-h@m),atol=1e-12)
    np.testing.assert_allclose(np.cov(a,rowvar=False),p-k@h@p,atol=1e-12)
    assert nis>=0
    np.testing.assert_array_equal(etkf(x,h[:0],y[:0],r[:0,:0])[0],x)


def test_fourier_coordinates_and_batch_forecast():
    s=PeriodicNS(24,.01);f=FourierState(s)
    w=taylor_green(s,mode=3);x=f.pack(w)
    np.testing.assert_allclose(f.unpack(x),w,atol=1e-14)
    u,v=s.velocity(w)
    np.testing.assert_allclose(f.H@x,np.stack((u,v),-1).ravel(),atol=1e-14)
    a=f.evolve(np.stack((x,.5*x)),.1)
    for i,z in enumerate((x,.5*x)):
        np.testing.assert_allclose(a[i],f.evolve(z,.1),atol=1e-12)
    assert s.divergence_rms(f.unpack(a[0]))<1e-12


def test_snapshot_and_discrepancy_covariance():
    rng=np.random.default_rng(2)
    var=np.array([.5,1.2,.8]);h=rng.normal(size=(2,3));g=rng.normal(size=(7,3))
    y=np.array([1.,-2.]);r=np.eye(2)*.1
    m,v=gaussian_snapshot(var,h,y,r,g)
    p=np.diag(var);k=p@h.T@np.linalg.inv(h@p@h.T+r)
    np.testing.assert_allclose(m,k@y)
    np.testing.assert_allclose(v,np.diag(g@(p-k@h@p)@g.T))
    res=rng.normal(size=(4,10));obs=np.array([1,4,7])
    a=observation_covariance(res,obs)
    assert np.min(np.linalg.eigvalsh(a))>=.15**2-1e-12
    np.testing.assert_allclose(isotropic_pairs(np.array([[1.,3.,2.,4.]])),[5.,5.,10.,10.])


def test_small_end_to_end_and_budgets():
    a=run(ntrain=2,trials=1,budgets=(4,))
    assert set(a["config"]["train_seeds"]).isdisjoint(a["config"]["test_seeds"])
    rows=[r for r in a["summary"] if r["step"]==10 and r["phase"]=="analysis"]
    assert len(rows)==9
    for r in rows:
        assert r["divergence_rms"]<1e-12
        assert np.isfinite(r["full_nlpd"])
        assert 0<=r["full_coverage90"]<=1
    d={r["model"]:r for r in rows}
    assert d["enkf"]["scalar_measurements"]==88
    assert d["snapshot"]["scalar_measurements"]==8
    assert d["open_loop"]["scalar_measurements"]==8
