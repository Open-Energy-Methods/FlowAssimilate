import numpy as np
import pytest
from flowassimilate.noise_calibration import calibration_differences, estimate_covariance


def test_replicate_signal_cancels():
    rng=np.random.default_rng(42)
    a,b=rng.normal(size=(100,8)),rng.normal(size=(100,8))
    signal=rng.normal(size=(100,8))*100
    np.testing.assert_allclose(calibration_differences(signal+a,signal+b),
                               (a-b)/np.sqrt(2),atol=1e-13)


@pytest.mark.parametrize("rho",[0.,.5,.8])
def test_covariance_recovery(rho):
    rng=np.random.default_rng(123)
    p=12
    R=(1-rho)*np.eye(p)+rho*np.ones((p,p))
    a,b=rng.multivariate_normal(np.zeros(p),R,size=(2,10000))
    S=estimate_covariance(calibration_differences(a,b))
    assert np.linalg.norm(S-R)/np.linalg.norm(R)<.06


@pytest.mark.parametrize("method",["diagonal","structured","robust"])
def test_small_sample(method):
    x=np.random.default_rng(9).normal(size=(6,48))
    S=estimate_covariance(x,method)
    np.testing.assert_allclose(S,S.T)
    assert np.linalg.eigvalsh(S).min()>0


def test_robust_contamination():
    x=np.random.default_rng(5).normal(size=(500,8))
    x[:5]+=100
    naive=estimate_covariance(x,"structured")
    robust=estimate_covariance(x,"robust")
    assert np.linalg.norm(robust-np.eye(8))<np.linalg.norm(naive-np.eye(8))


def test_invalid():
    with pytest.raises(ValueError):
        calibration_differences(np.zeros((3,4)),np.zeros((4,4)))
    with pytest.raises(ValueError):
        estimate_covariance(np.zeros((2,4)))
    with pytest.raises(ValueError):
        estimate_covariance(np.ones((4,4)),shrinkage=0)
