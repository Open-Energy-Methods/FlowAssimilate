import numpy as np
import pytest
h5py=pytest.importorskip("h5py")
from flowassimilate.external_audit import audit,checksum,coordinates,velocity_metrics


def test_periodic_taylor_green_diagnostics():
    n=64;x=2*np.pi*np.arange(n)/n
    x,y=np.meshgrid(x,x,indexing="ij")
    a=np.stack((np.sin(x)*np.cos(y),-np.cos(x)*np.sin(y)),axis=-1)
    z=velocity_metrics(a,2*np.pi,2*np.pi)
    np.testing.assert_allclose(z["energy"],.25)
    np.testing.assert_allclose(z["enstrophy"],.5)
    assert z["normalized_spectral_divergence"]<1e-12
    assert z["finite_difference_divergence_rms"]<1e-12
    assert z["longitudinal_energy_fraction"]<1e-24


def test_compressible_control_and_mean():
    n=32;x=2*np.pi*np.arange(n)/n
    x,y=np.meshgrid(x,x,indexing="ij")
    a=np.stack((np.sin(x)+.25,np.zeros_like(x)),axis=-1)
    z=velocity_metrics(a,2*np.pi,2*np.pi)
    assert z["normalized_spectral_divergence"]>.99
    np.testing.assert_allclose(z["mean_u"],.25)
    assert z["longitudinal_energy_fraction"]>.8


def test_fixture_schema_and_hash(tmp_path):
    p=tmp_path/"test.hdf5";n=16;x=np.arange(n)/n
    with h5py.File(p,"w") as f:
        for key in ("0001","0002"):
            g=f.create_group(key);g.create_dataset("data",data=np.zeros((3,n,n,2)))
            g["grid/x"]=x;g["grid/y"]=x;g["grid/t"]=np.arange(3)*.1
    z=audit(p,checksum(p),max_trajectories=1)
    assert z["trajectory_count"]==2
    assert len(z["records"])==6
    assert z["gates"]["all_unit_periodic_grid_candidates"]
    assert not z["gates"]["external_forecast_ready"]
    with pytest.raises(ValueError,match="SHA256 mismatch"):audit(p,"0"*64)


def test_endpoint_and_coordinate_rejection():
    z=coordinates(np.linspace(0,1,16),16,"x")
    assert z["periodic_length_candidate"]>1
    with pytest.raises(ValueError):coordinates([0,2,1],3,"x")
