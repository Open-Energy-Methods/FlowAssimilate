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


def vorticity_velocity(field,lx,ly):
    """Zero-mean velocity reconstruction, not an independently observed velocity."""
    a=np.asarray(field,float)
    if a.ndim!=2 or not np.isfinite(a).all():
        raise ValueError("finite scalar vorticity required")
    nx,ny=a.shape
    kx=2*np.pi*np.fft.fftfreq(nx,d=lx/nx)
    ky=2*np.pi*np.fft.fftfreq(ny,d=ly/ny)
    # Exclude Nyquist lines from the real-valued derivative inversion.
    wx=np.fft.fft2(a,norm="forward")
    w=wx.copy()
    w[0,0]=0
    if nx%2==0:w[nx//2,:]=0
    if ny%2==0:w[:,ny//2]=0
    x,y=np.meshgrid(kx,ky,indexing="ij")
    k2=x*x+y*y
    psi=np.divide(w,k2,out=np.zeros_like(w),where=k2>0)
    u=1j*y*psi;v=-1j*x*psi
    velocity=np.stack((np.fft.ifft2(u,norm="forward").real,
                       np.fft.ifft2(v,norm="forward").real),axis=-1)
    curl=1j*(x*v-y*u)
    denom=max(float(np.sum(abs(wx)**2)),1e-30)
    return velocity,dict(raw_mean_vorticity=float(a.mean()),
                         raw_vorticity_rms=float(np.sqrt(denom)),
                         raw_enstrophy=.5*denom,
                         excluded_vorticity_fraction=float(np.sum(abs(wx-w)**2)/denom),
                         curl_reconstruction_relative=float(np.linalg.norm(curl-w)/max(np.linalg.norm(w),1e-30)))


def audit_scalar(path,expected_sha=SHA256,max_trajectories=8):
    """Actual PDEInvBench root-array schema; audit only the training file."""
    path=Path(path);actual=checksum(path)
    if expected_sha and actual!=expected_sha:raise ValueError("SHA256 mismatch")
    if max_trajectories<1:raise ValueError("positive sample size required")
    with h5py.File(path,"r") as f:
        d=f["solutions"]
        if d.ndim!=5 or d.shape[-1]!=1 or d.shape[2]!=d.shape[3]:
            raise ValueError(f"unsupported scalar solutions shape {d.shape}")
        ntraj,nt,nx,ny,_=d.shape
        xc=coordinates(f["x-coordinate"][...],nx,"x")
        yc=coordinates(f["y-coordinate"][...],ny,"y")
        tc=coordinates(f["t-coordinate"][...],nt,"t")
        ts=np.asarray(f["t-coordinate"][...]).squeeze()
        periodic=bool(xc["uniform"] and yc["uniform"] and
                      np.isclose(xc["periodic_length_candidate"],1,rtol=1e-4) and
                      np.isclose(yc["periodic_length_candidate"],1,rtol=1e-4))
        ids=np.linspace(0,ntraj-1,min(ntraj,max_trajectories),dtype=int).tolist()
        records=[]
        if periodic:
            for i in ids:
                for t in np.linspace(0,nt-1,min(5,nt),dtype=int):
                    a=d[i,t,:,:,0]
                    vel,raw=vorticity_velocity(a,1.,1.)
                    records.append(dict(trajectory=i,step=int(t),time=float(ts[t]),
                        convention="xy_vorticity_zero_mean_velocity",**raw,**velocity_metrics(vel,1.,1.)))
        summary={}
        if records:
            for k in records[0]:
                if k in ("trajectory","step","time","convention"):continue
                v=[r[k] for r in records]
                summary[k]=dict(min=float(np.min(v)),median=float(np.median(v)),max=float(np.max(v)))
        return dict(provenance=dict(revision=REVISION,path=RELATIVE,source_url=URL,sha256=actual,
                                    bytes=path.stat().st_size,checksum_verified=bool(expected_sha)),
                    h5py_version=h5py.__version__,numpy_version=np.__version__,root_keys=list(f.keys()),
                    trajectory_count=ntraj,metadata=[dict(shape=list(d.shape),dtype=str(d.dtype),
                       x=xc,y=yc,t=tc,unit_periodic_grid_candidate=periodic)],
                    sampled_trajectories=ids,records=records,summary=summary,
                    gates=dict(all_unit_periodic_grid_candidates=periodic,stored_scalar_vorticity=True,
                               source_residual_viscosity_rule="0.8 / Re",
                               candidate_viscosity=0.8/107,
                               velocity_mean_assumed_zero=True,channel_axis_convention_confirmed=False,
                               dataset_license_confirmed=False,external_forecast_ready=False))


def forecast_pilot(path,ncases=4):
    """Training-only forward diagnostic from one stored initial vorticity field.

    x'=2*pi*x, t'=t, u'=2*pi*u, omega'=omega, nu'=(2*pi)^2*nu.
    No data fitting. Both pseudoscalar sign hypotheses are reported.
    """
    from .navier_stokes import PeriodicNS
    from .dynamics_study import trajectory
    with h5py.File(path,"r") as f:
        d=f["solutions"];n=d.shape[2]
        ts=np.asarray(f["t-coordinate"][...],float)
        xc=coordinates(f["x-coordinate"][...],n,"x")
        yc=coordinates(f["y-coordinate"][...],n,"y")
        if not (xc["uniform"] and yc["uniform"] and np.isclose(xc["periodic_length_candidate"],1) and np.isclose(yc["periodic_length_candidate"],1)):
            return dict(status="blocked_coordinate_domain",records=[])
        nu=.8/107
        s=PeriodicNS(n,nu*(2*np.pi)**2)
        # One interval and four intervals, to avoid a long costly integration.
        steps=[0,1,4]
        records=[]
        for i in np.linspace(0,d.shape[0]-1,min(ncases,d.shape[0]),dtype=int):
            raw=np.asarray(d[i,steps,:,:,0],float)
            for sign in (1.,-1.):
                targets=[s.project(s.fft(sign*a)) for a in raw]
                pred,_=trajectory(s,targets[0],ts[steps]-ts[0],.0025)
                for j,step in enumerate(steps[1:],1):
                    err=np.sqrt(np.sum(abs(pred[j]-targets[j])**2))
                    persist=np.sqrt(np.sum(abs(targets[0]-targets[j])**2))
                    total=np.sqrt(np.sum(abs(targets[j])**2))
                    discarded=float(np.sqrt(np.mean((sign*raw[j]-s.ifft(targets[j]))**2)))
                    records.append(dict(trajectory=int(i),sign=sign,step=step,elapsed=float(ts[step]-ts[0]),
                        resolved_vorticity_relative_error=float(err/max(total,1e-15)),
                        persistence_relative_error=float(persist/max(total,1e-15)),
                        raw_to_projected_vorticity_rms=discarded))
        return dict(status="diagnostic_only",source_viscosity=nu,solver_viscosity=nu*(2*np.pi)**2,records=records)


class CoordinateFourierFit:
    """Separable least squares on given unit-period coordinates.

    Fits all retained rectangular modes including the constant. The forward
    model removes the constant; its effect is reported in raw prediction error.
    Assumes samples of a scalar field, not cell averages.
    """
    def __init__(self,x,y,n):
        self.n=n
        self.k=np.arange(-((n-1)//3),((n-1)//3)+1)
        self.i=self.k%n
        self.a=np.exp(2j*np.pi*np.asarray(x)[:,None]*self.k)
        self.b=np.exp(2j*np.pi*np.asarray(y)[:,None]*self.k)
        self.condition_x=float(np.linalg.cond(self.a))
        self.condition_y=float(np.linalg.cond(self.b))
        if max(self.condition_x,self.condition_y)>1e4:raise ValueError("ill-conditioned Fourier sampling")
        self.ai=np.linalg.pinv(self.a,rcond=1e-12)
        self.bi=np.linalg.pinv(self.b,rcond=1e-12)

    def coefficients(self,w):
        c=self.ai@np.asarray(w,float)@self.bi.T
        # Enforce conjugate symmetry only to remove numerical roundoff.
        c=.5*(c+c[::-1,::-1].conj())
        out=np.zeros((self.n,self.n),complex)
        out[self.i[:,None],self.i[None,:]]=c
        return out

    def samples(self,w):
        c=w[self.i[:,None],self.i[None,:]]
        return (self.a@c@self.b.T).real


def coordinate_pilot(path,ncases=4):
    """Two competing coordinate hypotheses, both signs, training-only diagnostic.

    No fitting of physical parameters and no official test split access.
    """
    from .navier_stokes import PeriodicNS
    from .dynamics_study import trajectory
    with h5py.File(path,"r") as f:
        d=f["solutions"];n=d.shape[2];t=np.asarray(f["t-coordinate"][...],float)
        x=np.asarray(f["x-coordinate"][...],float);y=np.asarray(f["y-coordinate"][...],float)
        s=PeriodicNS(n,(2*np.pi)**2*.8/107)
        fits={"stored_coordinates":CoordinateFourierFit(x,y,n),
              "nominal_uniform":CoordinateFourierFit(np.arange(n)/n,np.arange(n)/n,n)}
        steps=[0,1,4];records=[];conditions={}
        for name,fit in fits.items():
            conditions[name]=dict(x=fit.condition_x,y=fit.condition_y)
            for i in np.linspace(0,d.shape[0]-1,min(ncases,d.shape[0]),dtype=int):
                raw=np.asarray(d[i,steps,:,:,0],float)
                for sign in (1.,-1.):
                    coeff=[fit.coefficients(sign*a) for a in raw]
                    targets=[s.project(a) for a in coeff]
                    pred,_=trajectory(s,targets[0],t[steps]-t[0],.0025)
                    for j,step in enumerate(steps):
                        denom=max(float(np.sqrt(np.mean(raw[j]**2))),1e-15)
                        estimate=sign*fit.samples(pred[j])
                        projected=sign*fit.samples(targets[j])
                        reconstructed=sign*fit.samples(coeff[j])
                        records.append(dict(hypothesis=name,trajectory=int(i),sign=sign,step=step,
                           elapsed=float(t[step]-t[0]),raw_vorticity_rms=denom,
                           raw_sample_mean=float(raw[j].mean()),
                           fitted_constant=float((sign*coeff[j][0,0]).real),
                           fit_relative_residual=float(np.sqrt(np.mean((reconstructed-raw[j])**2))/denom),
                           projected_relative_residual=float(np.sqrt(np.mean((projected-raw[j])**2))/denom),
                           forecast_relative_rmse=float(np.sqrt(np.mean((estimate-raw[j])**2))/denom),
                           persistence_relative_rmse=float(np.sqrt(np.mean((raw[0]-raw[j])**2))/denom),
                           resolved_relative_error=float(np.linalg.norm(pred[j]-targets[j])/max(np.linalg.norm(targets[j]),1e-15)),
                           fitted_zero_mean_energy_unit_domain=float(s.invariants(targets[j])[0]/(2*np.pi)**2),
                           fitted_enstrophy=float(s.invariants(targets[j])[1])))
        return dict(status="diagnostic_only",conditions=conditions,
            coordinate_gap=dict(x=float(1+x[0]-x[-1]),y=float(1+y[0]-y[-1])),
            source_viscosity=.8/107,solver_viscosity=s.nu,records=records)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("file",type=Path);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--max-trajectories",type=int,default=8)
    a=p.parse_args()
    result=audit_scalar(a.file,max_trajectories=a.max_trajectories)
    result["forecast_pilot"]=forecast_pilot(a.file)
    result["coordinate_pilot"]=coordinate_pilot(a.file)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("PROVENANCE",json.dumps(result["provenance"]))
    print("SCHEMA",json.dumps(dict(trajectory_count=result["trajectory_count"],first=result["metadata"][0],sampled=result["sampled_trajectories"])))
    print("SUMMARY",json.dumps(result["summary"]))
    print("GATES",json.dumps(result["gates"]))
    print("PILOT",json.dumps(result["forecast_pilot"]))
    print("COORDINATE_PILOT",json.dumps(result["coordinate_pilot"]))

if __name__=="__main__":
    main()
