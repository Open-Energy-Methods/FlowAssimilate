import numpy as np
import pytest
from flowassimilate.geometry import sensor_sites, standardized_noise


@pytest.mark.parametrize("family", ["random","uniform","clustered","blind_region"])
def test_geometry(family):
    a=sensor_sites(16,8,family,42)
    b=sensor_sites(16,24,family,42)
    assert len(set(b))==24
    assert np.all((b>=0)&(b<256))
    np.testing.assert_array_equal(a,b[:8])
    np.testing.assert_array_equal(b,sensor_sites(16,24,family,42))


@pytest.mark.parametrize("family", ["gaussian","student_t","correlated"])
def test_noise(family):
    x=standardized_noise(30000,4,family,42)
    assert x.shape==(30000,8)
    assert abs(x.mean())<.04
    assert abs(x.var()-1)<.08
    corr=np.corrcoef(x.T)[0,1]
    assert abs(corr-(.5 if family=="correlated" else 0))<.04


def test_invalid():
    with pytest.raises(ValueError):
        sensor_sites(4,17,"uniform",1)
    with pytest.raises(ValueError):
        standardized_noise(2,2,"invalid",1)
