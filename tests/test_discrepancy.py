import numpy as np
from flowassimilate.discrepancy import (geometry, combine, posterior, fit_scale, run, scalar_indices)
from flowassimilate.gaussian import condition, predict


def test_posterior_matches_latent_form():
    rng = np.random.default_rng(42)
    b = rng.normal(size=(24, 8))
    d = rng.normal(size=(12, 8))
    obs, test = np.arange(8), np.arange(8,24)
    y = rng.normal(size=8)
    m,v,_,_ = posterior(b,d,obs,test,y,.2)
    a,l = condition(b[obs],y,.2)
    ref,var = predict(b[test],a,l)
    np.testing.assert_allclose(m,ref,atol=1e-10)
    np.testing.assert_allclose(v,var,atol=1e-10)


def test_white_residual_is_latent_not_only_measurement_noise():
    b = np.ones((4,1))
    m,v,_,_ = posterior(b,np.zeros((2,1)),np.array([0]),np.array([1]),np.array([2.]),.2,.3)
    np.testing.assert_allclose(m,2/(1+.04+.09))
    np.testing.assert_allclose(v,1+.09-1/(1+.04+.09))


def test_amplitude_fit_known_scalar_covariance():
    # y^2=4, low covariance 1, noise variance 0; optimum high std sqrt(3).
    grid=np.array([0.,1.,np.sqrt(3),2.,3.])
    fit,_=fit_scale([(np.array([2.]),np.ones((1,1)),np.ones((1,1)),0.)],grid)
    assert fit==np.sqrt(3)


def test_shifted_energy_and_divergence():
    _,g=geometry()
    np.testing.assert_allclose(np.linalg.norm(g["high"][0]),np.linalg.norm(g["shifted"][0]))
    b,d=combine(g["low"],g["high"],.7)
    np.testing.assert_allclose(d,0,atol=1e-12)
    assert b.shape[0]==1152
    np.testing.assert_array_equal(scalar_indices([1,3]),[2,3,6,7])


def test_smoke_and_frozen_fit():
    a=run(ntrain=2,trials=2,budgets=(4,))
    b=run(ntrain=2,trials=1,budgets=(4,))
    assert a["fit"]==b["fit"]
    assert len(a["records"])==60
    assert a["records"][:30]==b["records"]
    for row in a["records"]:
        assert 0<=row["coverage90"]<=1
        assert np.isfinite(row["nlpd"])
        if row["model"] in ("truncated","spectral_learned","oracle"):
            assert row["divergence_rms"]<1e-12
        if row["model"]=="white_residual":
            assert row["divergence_rms"] is None
