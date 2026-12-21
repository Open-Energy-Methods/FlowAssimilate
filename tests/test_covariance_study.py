import numpy as np
import pytest
from flowassimilate.covariance_study import common_mask,GEOMETRIES,BUDGETS
from flowassimilate.geometry import sensor_sites
from flowassimilate.robustness import observation,SEED


@pytest.mark.parametrize("case",[1060,1064,1071])
def test_mask(case):
    mask=common_mask(16,case)
    assert len(mask)>0
    np.testing.assert_array_equal(mask,common_mask(16,case))
    for g in GEOMETRIES:
        for b in BUDGETS:
            sites=sensor_sites(16,b,g,SEED+case)
            obs=(2*sites[:,None]+np.arange(2)).ravel()
            assert not np.intersect1d(mask,obs).size


def test_covariance():
    fit=dict(sigma=2.,resmean=np.zeros((20,4)))
    setup=dict(obs=np.arange(4),full=np.ones((20,4)),eps=np.zeros((20,4)),
               cov=[np.eye(4)*.1]*20)
    _,y,a=observation(fit,setup,"nominal",0)
    setup["assumed_rho"]=.5
    _,z,b=observation(fit,setup,"nominal",0)
    np.testing.assert_array_equal(y,z)
    np.testing.assert_allclose(a,4.1*np.eye(4))
    np.testing.assert_allclose(b,2.1*np.eye(4)+2*np.ones((4,4)))
    assert np.min(np.linalg.eigvalsh(b))>0
    setup["assumed_rho"]=1.
    with pytest.raises(ValueError):
        observation(fit,setup,"nominal",0)
