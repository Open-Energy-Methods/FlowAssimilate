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

def test_scalar_vorticity_reconstruction_and_schema(tmp_path):
    from flowassimilate.external_audit import vorticity_velocity,audit_scalar
    n=16;x=np.arange(n)/n
    xx,yy=np.meshgrid(x,x,indexing="ij")
    w=4*np.pi*np.sin(2*np.pi*xx)*np.sin(2*np.pi*yy)
    v,r=vorticity_velocity(w,1.,1.)
    np.testing.assert_allclose(v[...,0],np.sin(2*np.pi*xx)*np.cos(2*np.pi*yy),atol=1e-13)
    np.testing.assert_allclose(v[...,1],-np.cos(2*np.pi*xx)*np.sin(2*np.pi*yy),atol=1e-13)
    assert r["curl_reconstruction_relative"]<1e-12
    p=tmp_path/"scalar.hdf5"
    with h5py.File(p,"w") as f:
        f["solutions"]=np.tile(w[None,None,:,:,None],(2,5,1,1,1))
        f["x-coordinate"]=x;f["y-coordinate"]=x;f["t-coordinate"]=np.arange(5)*.1
    z=audit_scalar(p,checksum(p),max_trajectories=1)
    assert z["trajectory_count"]==2
    assert len(z["records"])==5
    assert z["gates"]["stored_scalar_vorticity"] and not z["gates"]["external_forecast_ready"]


def test_unit_domain_scaling():
    from flowassimilate.external_audit import vorticity_velocity
    from flowassimilate.navier_stokes import PeriodicNS
    n=24;x=np.arange(n)/n
    xx,yy=np.meshgrid(x,x,indexing="ij")
    w=4*np.pi*np.sin(2*np.pi*xx)*np.sin(2*np.pi*yy)
    v,_=vorticity_velocity(w,1.,1.)
    s=PeriodicNS(n,.01*(2*np.pi)**2)
    u=np.stack(s.velocity(s.fft(w)),axis=-1)
    np.testing.assert_allclose(u,2*np.pi*v,atol=1e-12)

def test_nonuniform_fourier_fit_roundtrip():
    from flowassimilate.external_audit import CoordinateFourierFit
    from flowassimilate.navier_stokes import PeriodicNS,taylor_green
    n=24;x=np.arange(n)/n+.001*np.sin(2*np.pi*np.arange(n)/n)
    f=CoordinateFourierFit(x,x,n)
    s=PeriodicNS(n,.01)
    w=taylor_green(s,mode=3)
    raw=f.samples(w)+.2
    z=f.coefficients(raw)
    np.testing.assert_allclose(z[0,0],.2,atol=1e-12)
    np.testing.assert_allclose(s.project(z),w,atol=1e-12)
    np.testing.assert_allclose(f.samples(z),raw,atol=1e-12)
