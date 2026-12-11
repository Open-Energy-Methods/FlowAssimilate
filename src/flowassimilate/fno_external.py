"""Independent FNO-format dataset qualification and locked external assimilation."""
import argparse,hashlib,json,time,platform
from pathlib import Path
import numpy as np
from .navier_stokes import PeriodicNS,transfer_grid
from .ensemble import FourierState,etkf
from .hybrid import simplex,condition,marginal_variance,forecast
from .sequential import scores

REVISION="42e044675bced9c4a38c5dad5ac5f255614db316"
SHA256="7699308f83f8282de646345aa2ffbaf88290544787bc7427dec11ddf9ed96276"
URL=f"https://huggingface.co/datasets/abelsr1710/navier-stokes-2d-fno/resolve/{REVISION}/data/train-00000-of-00001.parquet"
TRAIN=tuple(range(32))
VALIDATION=tuple(range(900,912))
TEST=tuple(range(1000,1024))
STEPS=6
ALPHA=.025
GAMMA=1.
DT=1.
NU=.001*(2*np.pi)**2
SEED=20261217
MODELS=("hybrid","enkf","snapshot","open_loop","persistence")


def checksum(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()


class Dataset:
    def __init__(self,path,expected=SHA256):
        import pyarrow.parquet as pq
        self.sha=checksum(path)
        if expected and self.sha!=expected:raise ValueError("published SHA256 mismatch")
        self.file=pq.ParquetFile(path)
        if self.file.metadata.num_rows!=1200 or "vorticity" not in self.file.schema_arrow.names:
            raise ValueError("unexpected upstream schema")

    def read(self,ids):
        """Decode only row groups intersecting requested IDs; never use other rows."""
        ids=tuple(ids)
        if len(set(ids))!=len(ids) or min(ids)<0 or max(ids)>=1200:
            raise ValueError("invalid row IDs")
        out={};offset=0
        for g in range(self.file.num_row_groups):
            size=self.file.metadata.row_group(g).num_rows
            wanted=[i for i in ids if offset<=i<offset+size]
            if wanted:
                table=self.file.read_row_group(g,columns=["vorticity"])
                col=table.column("vorticity")
                for i in wanted:
                    a=np.asarray(col[i-offset].as_py(),dtype=float)
                    if a.shape!=(64,64,20) or not np.isfinite(a).all():
                        raise ValueError(f"unexpected field shape/values row {i}")
                    out[i]=np.moveaxis(a,-1,0)[:STEPS]
            offset+=size
        return np.array([out[i] for i in ids])


class ForcedNS(PeriodicNS):
    """FNO unit-torus forcing, mapped to 2π coordinates; vorticity unchanged."""
    def __init__(self,n,nu=NU,amplitude=.1):
        super().__init__(n,nu)
        x,y=np.meshgrid(self.x,self.x,indexing="ij")
        self.force=self.project(self.fft(amplitude*(np.sin(x+y)+np.cos(x+y))))

    def rhs(self,w):
        return super().rhs(w)+self.force


class ExternalState(FourierState):
    def evolve(self,x,duration=DT,cap=.05):
        return super().evolve(x,duration,cap)


def qualify(data):
    """Fixed physics hypothesis, four TRAIN rows; no selection on validation/test."""
    s=ForcedNS(64);mid=ForcedNS(48);records=[]
    for i,raw in enumerate(data[:4]):
        a=s.fft(raw[0]);b=s.fft(raw[1])
        w=s.project(a);target=s.project(b)
        w1,_=s.advance(w,DT,.025)
        w2,_=s.advance(w,DT,.0125)
        m1,_=mid.advance(transfer_grid(w,s,mid),DT,.0125)
        norm=max(np.linalg.norm(b),1e-12)
        records.append(dict(row=TRAIN[i],mean_fraction=float(abs(a[0,0])/max(np.linalg.norm(a),1e-12)),
          projection_fraction=float(np.linalg.norm(b-target)/norm),
          forecast_rel=float(np.linalg.norm(w2-b)/norm),
          persistence_rel=float(np.linalg.norm(a-b)/norm),
          temporal_rel=float(np.linalg.norm(w1-w2)/norm),
          grid_rel=float(np.linalg.norm(m1-transfer_grid(w2,s,mid))/norm)))
    gate=dict(max_forecast=max(r["forecast_rel"] for r in records),
              max_projection=max(r["projection_fraction"] for r in records),
              max_mean=max(r["mean_fraction"] for r in records),
              max_temporal=max(r["temporal_rel"] for r in records),
              max_grid=max(r["grid_rel"] for r in records),
              beats_persistence=all(r["forecast_rel"]<r["persistence_rel"] for r in records))
    gate["passed"]=bool(gate["max_forecast"]<.05 and gate["max_projection"]<.05 and gate["max_mean"]<.01 and
                        gate["max_temporal"]<.005 and gate["max_grid"]<.02 and gate["beats_persistence"])
    return dict(records=records,gate=gate)


def fields(raw,state):
    """Map scalar reference to zero-mean velocity in solver units.

    Use all non-Nyquist source Fourier modes for full sampled velocity;
    coarse retained truth uses exact Fourier restriction, not downsampling.
    """
    s=ForcedNS(64)
    w=s.fft(raw)
    w[...,0,0]=0
    w[...,32,:]=0;w[...,:,32]=0
    u,v=s.velocity(w)
    stride=64//state.solver.n
    full=np.stack((u[...,::stride,::stride],v[...,::stride,::stride]),axis=-1).reshape(raw.shape[:-2]+(-1,))
    x=state.pack(transfer_grid(w,s,state.solver))
    return x,full


def fit_prior(state,raw):
    x,f=fields(raw,state);residual=f-x@state.H.T
    mean=x.mean(0)
    # Centered per-coordinate variances, full diagonal prior; no stationarity assumption.
    var=np.mean((x-mean)**2,axis=0)
    q=[];bias=[]
    for t in range(STEPS-1):
        e=x[:,t+1]-state.evolve(x[:,t])
        bias.append(e.mean(0));q.append(np.mean((e-e.mean(0))**2,axis=0))
    scale=float(np.sqrt(np.mean(f**2)))
    return dict(mean=mean,var=var,q=np.array(q),bias=np.array(bias),
                residual=residual-residual.mean(0),resmean=residual.mean(0),
                sigma=.15*scale,scale=scale)


def trial(state,fit,raw,case,budget,z):
    x,full=fields(raw,state)
    rng=np.random.default_rng(SEED+case)
    sites=rng.permutation(state.solver.n**2)[:budget]
    obs=(2*sites[:,None]+np.arange(2)).ravel()
    unobs=np.setdiff1d(np.arange(state.H.shape[0]),obs)
    h=state.H[obs]
    y=full[:,obs]+fit["sigma"]*rng.standard_normal((STEPS,len(obs)))-fit["resmean"][:,obs]
    rr=[]
    for t in range(STEPS):
        # Advanced indexing can transpose dimensions; explicitly use 2D slice.
        a=fit["residual"][:,t][:,obs]
        cov=a.T@a/len(a)
        rr.append(fit["sigma"]**2*np.eye(len(obs))+.5*cov+.5*np.diag(np.diag(cov)))
    extra=np.mean(fit["residual"]**2,axis=0)
    init=fit["mean"][0]+rng.standard_normal((64,state.ncoef))*np.sqrt(fit["var"][0])
    noise=rng.standard_normal((STEPS-1,64,state.ncoef))*np.sqrt(fit["q"][:,None,:])
    out=[]
    def record(model,t,phase,mean,var,nis,seconds):
        # score retained field and full residual-mean-corrected field separately
        metrics=scores(state,mean,var,x[t],full[t]-fit["resmean"][t],unobs,extra[t])
        # score values in solver velocity units, plus normalized RMSE.
        metrics["normalized_full_rmse"]=metrics["full_rmse"]/fit["scale"]
        count=2*budget*(1 if model in ("snapshot","open_loop","persistence") else t+int(phase=="analysis"))
        out.append(dict(row=case,budget=budget,step=t,phase=phase,model=model,nis=nis,
                        scalar_measurements=count,seconds=seconds,**metrics))
    m=fit["mean"][0].copy();p=np.diag(fit["var"][0])
    for t in range(STEPS):
        if t:
            tic=time.perf_counter()
            m,p=forecast(state,m,p,z[t-1],fit["var"][t],fit["q"][t-1],ALPHA,GAMMA)
            m+=fit["bias"][t-1]
            record("hybrid",t,"forecast",m,marginal_variance(state.H,p),None,time.perf_counter()-tic)
        tic=time.perf_counter()
        m,p,nis=condition(m,p,h,y[t],rr[t])
        record("hybrid",t,"analysis",m,marginal_variance(state.H,p),nis,time.perf_counter()-tic)
        tic=time.perf_counter()
        a,c,nis=condition(fit["mean"][t],np.diag(fit["var"][t]),h,y[t],rr[t])
        record("snapshot",t,"analysis",a,marginal_variance(state.H,c),nis,time.perf_counter()-tic)
    for model in ("enkf","open_loop","persistence"):
        ens=init.copy()
        for t in range(STEPS):
            if t:
                tic=time.perf_counter()
                if model!="persistence":ens=state.evolve(ens)+fit["bias"][t-1]+noise[t-1]
                record(model,t,"forecast",ens.mean(0),(ens@state.H.T).var(0,ddof=1),None,time.perf_counter()-tic)
            tic=time.perf_counter();nis=None
            if t==0 or model=="enkf":ens,nis=etkf(ens,h,y[t],rr[t])
            record(model,t,"analysis",ens.mean(0),(ens@state.H.T).var(0,ddof=1),nis,time.perf_counter()-tic)
    return out


KEYS=("full_rmse","normalized_full_rmse","resolved_rmse","full_coverage90","resolved_coverage90",
      "full_nlpd","resolved_nlpd","full_width90","resolved_width90","energy","enstrophy",
      "truth_resolved_energy","truth_resolved_enstrophy","divergence_rms","seconds")


def summarize(records,ids):
    n=len(ids);groups={}
    for r in records:groups.setdefault((r["budget"],r["step"],r["phase"],r["model"]),[]).append(r)
    idx=np.random.default_rng(SEED+100).integers(0,n,(2000,n))
    summary=[];pairs=[]
    for (b,t,phase,m),rr in sorted(groups.items()):
        rr=sorted(rr,key=lambda r:r["row"])
        assert [r["row"] for r in rr]==sorted(ids)
        rec=dict(budget=b,step=t,phase=phase,model=m,scalar_measurements=rr[0]["scalar_measurements"])
        for k in KEYS:
            v=np.array([r[k] for r in rr])
            rec[k]=float(v.mean())
            if k!="seconds":rec[k+"_ci95"]=np.quantile(v[idx].mean(1),[.025,.975]).tolist()
        nn=[r["nis"] for r in rr if r["nis"] is not None];rec["nis"]=float(np.mean(nn)) if nn else None
        summary.append(rec)
        if m=="hybrid" and t==STEPS-1 and phase=="analysis":
            for ref in MODELS[1:]:
                other=sorted(groups[b,t,phase,ref],key=lambda r:r["row"])
                for k in ("full_rmse","full_nlpd"):
                    d=np.array([a[k]-c[k] for a,c in zip(rr,other)])
                    pairs.append(dict(budget=b,reference=ref,metric=k,difference=float(d.mean()),ci95=np.quantile(d[idx].mean(1),[.025,.975]).tolist()))
    return summary,pairs


def run(path):
    start=time.perf_counter()
    d=Dataset(path)
    assert len(set(TRAIN+VALIDATION+TEST))==len(TRAIN+VALIDATION+TEST)
    raw=d.read(TRAIN)
    qual=qualify(raw)
    result=dict(provenance=dict(url=URL,revision=REVISION,sha256=d.sha,license="MIT per dataset card",
                         rows=d.file.metadata.num_rows,bytes=Path(path).stat().st_size),
                config=dict(train=list(TRAIN),validation=list(VALIDATION),test=list(TEST),
                            alpha=ALPHA,gamma=GAMMA,dt=DT,nu_unit=.001,nu_solver=NU,
                            forcing="0.1*(sin(x+y)+cos(x+y)) in 2pi domain",frames=STEPS,
                            python=platform.python_version(),numpy=np.__version__),
                qualification=qual,status="blocked_physics_gate")
    print("QUALIFICATION",json.dumps(qual),flush=True)
    if not qual["gate"]["passed"]:
        return result
    state=ExternalState(ForcedNS(16));fit=fit_prior(state,raw)
    z=[simplex(state.ncoef,SEED+t) for t in range(STEPS-1)]
    lock=dict(config=result["config"],provenance=result["provenance"],
              qualification=qual,noise_std=fit["sigma"],training_velocity_rms=fit["scale"],
              model_n=16,reference_n=64,state_dimension=state.ncoef,
              quadrature_members=state.ncoef+1,budgets=[8,24])
    lock["sha256"]=hashlib.sha256(json.dumps(lock,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    result["lock"]=lock
    print("LOCK",json.dumps(lock),flush=True)
    # Validation diagnostic only, never modifies alpha/gamma or covariance training.
    for name,ids in (("validation",VALIDATION),("test",TEST)):
        data=d.read(ids)
        records=[r for i,a in zip(ids,data) for b in (8,24) for r in trial(state,fit,a,i,b,z)]
        summary,pairs=summarize(records,ids)
        result[name]=dict(summary=summary,paired=pairs,records=records)
    final=next(r for r in result["test"]["summary"] if r["budget"]==24 and r["step"]==STEPS-1 and r["phase"]=="analysis" and r["model"]=="hybrid")
    pair=result["test"]["paired"]
    rmse=next(r for r in pair if r["budget"]==24 and r["reference"]=="open_loop" and r["metric"]=="full_rmse")
    nlpd=next(r for r in pair if r["budget"]==24 and r["reference"]=="snapshot" and r["metric"]=="full_nlpd")
    result["gate"]=dict(coverage=all(.85<=final[k]<=.95 for k in ("full_coverage90","resolved_coverage90")),
                       improves_open_loop=rmse["ci95"][1]<0,improves_snapshot_nlpd=nlpd["ci95"][1]<0)
    result["gate"]["passed"]=all(result["gate"].values())
    result["status"]="held_out_complete"
    result["elapsed_seconds"]=time.perf_counter()-start
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("file",type=Path);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();r=run(a.file)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(r,allow_nan=False)+"\n")
    print("PROVENANCE",json.dumps(r["provenance"]))
    print("STATUS",r["status"])
    if "test" in r:
        print("GATE",json.dumps(r["gate"]))
        print("RUNTIME",r["elapsed_seconds"])
        for split in ("validation","test"):
            for row in r[split]["summary"]:
                if row["step"] in (0,5) and (row["phase"]=="analysis" or row["model"]=="hybrid"):
                    print("RESULT",json.dumps(dict(split=split,**{k:row[k] for k in ("budget","step","phase","model","full_rmse","normalized_full_rmse","resolved_rmse","full_coverage90","resolved_coverage90","full_nlpd","full_width90","nis","scalar_measurements","seconds","divergence_rms")})))
            for row in r[split]["paired"]:print("PAIRED",json.dumps(dict(split=split,**row)))

if __name__=="__main__":
    main()
