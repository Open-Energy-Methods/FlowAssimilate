"""Read-only qualification of a pinned external periodic velocity dataset.

No fields are redistributed, projected, or used to train a model by this audit.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import h5py

REVISION="3cb36def0719747e97b915718b3b924347dc0a41"
RELATIVE="navier-stokes-unforced-2d-64/train/107.hdf5"
SHA256="54c9ad350cbef87ceb5635ed2c5e20fb5bb87da65ddaa1ea13c5d4547e128d57"
URL=f"https://huggingface.co/datasets/DabbyOWL/PDE_Inverse_Problem_Benchmarking/resolve/{REVISION}/{RELATIVE}"


def checksum(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()


def coordinates(value,n,label):
    a=np.asarray(value,dtype=float).squeeze()
    if a.ndim!=1 or len(a)!=n or n<3 or not np.isfinite(a).all():
        raise ValueError(f"{label}: expected finite 1D coordinates of length {n}")
    delta=np.diff(a)
    if np.min(delta)<=0:
        raise ValueError(f"{label}: coordinates must strictly increase")
    spacing=float(delta.mean())
    uniform=bool(np.allclose(delta,spacing,rtol=1e-4,atol=1e-9))
    return dict(n=n,first=float(a[0]),last=float(a[-1]),mean_step=spacing,
                min_step=float(delta.min()),max_step=float(delta.max()),
                uniform=uniform,periodic_length_candidate=spacing*n)


def velocity_metrics(field,lx,ly):
    """Field order (x,y,component), no cleaning. Nyquist derivative set to zero."""
    a=np.asarray(field,float)
    if a.ndim!=3 or a.shape[-1]!=2 or not np.isfinite(a).all():
        raise ValueError("expected finite (x,y,2) velocity")
    nx,ny=a.shape[:2]
    dx,dy=lx/nx,ly/ny
    kx=2*np.pi*np.fft.fftfreq(nx,d=dx)
    ky=2*np.pi*np.fft.fftfreq(ny,d=dy)
    kx_full=kx.copy();ky_full=ky.copy()
    if nx%2==0:kx[nx//2]=0
    if ny%2==0:ky[ny//2]=0
    x,y=np.meshgrid(kx,ky,indexing="ij")
    u,v=np.moveaxis(a,-1,0)
    U,V=np.fft.fft2(u,norm="forward"),np.fft.fft2(v,norm="forward")
    div=1j*(x*U+y*V)
    curl=1j*(x*V-y*U)
    k2=x*x+y*y
    grad2=float(np.sum(k2*(abs(U)**2+abs(V)**2)))
    rms=lambda z:float(np.sqrt(np.mean(abs(z)**2)))
    divr=float(np.sqrt(np.sum(abs(div)**2)))
    dr=(np.roll(u,-1,axis=0)-np.roll(u,1,axis=0))/(2*dx)+(np.roll(v,-1,axis=1)-np.roll(v,1,axis=1))/(2*dy)
    longitudinal=np.divide(abs(div)**2,k2,out=np.zeros_like(k2),where=k2>0)
    e=abs(U)**2+abs(V)**2
    ex,ey=np.meshgrid(np.fft.fftfreq(nx)*nx,np.fft.fftfreq(ny)*ny,indexing="ij")
    high=(3*abs(ex)>=nx)|(3*abs(ey)>=ny)
    denom=max(float(e.sum()),1e-30)
    nyq=np.zeros_like(e,dtype=bool)
    if nx%2==0:nyq[nx//2,:]=True
    if ny%2==0:nyq[:,ny//2]=True
    return dict(energy=.5*float(e.sum()),enstrophy=.5*float(np.sum(abs(curl)**2)),
                mean_u=float(u.mean()),mean_v=float(v.mean()),mean_velocity_norm=float(np.hypot(u.mean(),v.mean())),
                velocity_rms=float(np.sqrt(denom)),spectral_divergence_rms=divr,
                normalized_spectral_divergence=divr/max(np.sqrt(grad2),1e-15),
                finite_difference_divergence_rms=rms(dr),
                longitudinal_energy_fraction=float(longitudinal.sum()/denom),
                nyquist_energy_fraction=float(e[nyq].sum()/denom),
                beyond_two_thirds_energy_fraction=float(e[high].sum()/denom))


def audit(path,expected_sha=SHA256,max_trajectories=8):
    path=Path(path)
    actual=checksum(path)
    if expected_sha and actual!=expected_sha:
        raise ValueError(f"SHA256 mismatch: {actual}")
    if max_trajectories<1:raise ValueError("positive sample size required")
    with h5py.File(path,"r") as f:
        groups=sorted(k for k in f if isinstance(f[k],h5py.Group) and "data" in f[k])
        if not groups:raise ValueError("no trajectory groups containing data")
        metadata=[];records=[]
        selected=set(groups[i] for i in np.linspace(0,len(groups)-1,min(len(groups),max_trajectories),dtype=int))
        for key in groups:
            g=f[key];d=g["data"]
            if d.ndim!=4 or d.shape[-1]!=2 or d.shape[1]!=d.shape[2]:
                raise ValueError(f"{key}: unsupported shape {d.shape}")
            nt,nx,ny,_=d.shape
            xc=coordinates(g["grid/x"][...],nx,"x")
            yc=coordinates(g["grid/y"][...],ny,"y")
            tc=coordinates(g["grid/t"][...],nt,"t")
            periodic_candidate=bool(xc["uniform"] and yc["uniform"] and
                np.isclose(xc["periodic_length_candidate"],1,rtol=1e-4) and
                np.isclose(yc["periodic_length_candidate"],1,rtol=1e-4))
            metadata.append(dict(id=key,shape=list(d.shape),dtype=str(d.dtype),x=xc,y=yc,t=tc,
                                 unit_periodic_grid_candidate=periodic_candidate))
            if key not in selected:continue
            if not periodic_candidate:continue
            ts=g["grid/t"][...].squeeze()
            for step in np.linspace(0,nt-1,min(5,nt),dtype=int):
                a=d[int(step)]
                # The guide does not establish component/axis convention unambiguously.
                # Compare two physical hypotheses; do not silently select one.
                for convention,b in (("xy_uv",a),("yx_uv",a.transpose(1,0,2))):
                    z=velocity_metrics(b,xc["periodic_length_candidate"],yc["periodic_length_candidate"])
                    records.append(dict(trajectory=key,step=int(step),time=float(ts[step]),convention=convention,**z))
        summary={}
        for name in ("xy_uv","yx_uv"):
            rr=[r for r in records if r["convention"]==name]
            if rr:
                keys=[k for k in rr[0] if k not in ("trajectory","step","time","convention")]
                summary[name]={k:dict(min=float(np.min([r[k] for r in rr])),
                    median=float(np.median([r[k] for r in rr])),max=float(np.max([r[k] for r in rr]))) for k in keys}
        return dict(provenance=dict(revision=REVISION,path=RELATIVE,source_url=URL,sha256=actual,
                                    bytes=path.stat().st_size,checksum_verified=bool(expected_sha)),
                    h5py_version=h5py.__version__,numpy_version=np.__version__,
                    root_keys=list(f.keys()),trajectory_count=len(groups),metadata=metadata,
                    sampled_trajectories=sorted(selected),records=records,summary=summary,
                    gates=dict(all_unit_periodic_grid_candidates=all(r["unit_periodic_grid_candidate"] for r in metadata),
                               channel_axis_convention_confirmed=False,viscosity_conversion_confirmed=False,
                               dataset_license_confirmed=False,external_forecast_ready=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("file",type=Path);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--max-trajectories",type=int,default=8)
    a=p.parse_args()
    result=audit(a.file,max_trajectories=a.max_trajectories)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("PROVENANCE",json.dumps(result["provenance"]))
    print("SCHEMA",json.dumps(dict(trajectory_count=result["trajectory_count"],first=result["metadata"][0],sampled=result["sampled_trajectories"])))
    print("SUMMARY",json.dumps(result["summary"]))
    print("GATES",json.dumps(result["gates"]))

if __name__=="__main__":
    main()
