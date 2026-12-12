"""Training-only convention hypotheses followed by independently locked confirmation.

The first documented FNO hypothesis failed. This module does not change that result.
All choices below are restricted to the existing external training subset.
"""
import argparse,hashlib,itertools,json,platform,time
from pathlib import Path
import numpy as np
from .navier_stokes import transfer_grid
from .hybrid import simplex
from .fno_external import (Dataset,ForcedNS,ExternalState,TRAIN,VALIDATION,TEST,
    STEPS,ALPHA,GAMMA,SEED,MODELS,fit_prior,trial,summarize,URL,REVISION)

SCREEN=TRAIN[:4]
CONFIRM=TRAIN[4:12]
DTS=(.5,.75,1.,1.25,1.5,2.)
NUS=(.0005,.001,.002)
SIGNS=(1.,-1.)
FORCES=(.1,0.,-.1)


def model(n,config):
    return ForcedNS(n,config["nu"]*(2*np.pi)**2,config["force"])


class ConfiguredState(ExternalState):
    def __init__(self,config,n=16):
        self.duration=config["dt"]
        super().__init__(model(n,config))

    def evolve(self,x,duration=None,cap=.025):
        return super().evolve(x,self.duration if duration is None else duration,cap)


def select(raw):
    """Fixed finite grid, low-mode screening at N=32, first interval, four rows."""
    s=ForcedNS(64)
    w0=s.fft(raw[:,0]);w1=s.fft(raw[:,1])
    table=[]
    for dt,nu,sign,force in itertools.product(DTS,NUS,SIGNS,FORCES):
        c=dict(dt=dt,nu=nu,sign=sign,force=force)
        mid=model(32,c)
        a=transfer_grid(sign*w0,s,mid)
        b=transfer_grid(sign*w1,s,mid)
        pred,_=mid.advance(a,dt,.025)
        norm=np.maximum(np.linalg.norm(b.reshape(len(b),-1),axis=1),1e-12)
        e=np.linalg.norm((pred-b).reshape(len(b),-1),axis=1)/norm
        table.append(dict(**c,mean_rel=float(e.mean()),max_rel=float(e.max())))
    ordered=sorted(table,key=lambda z:(z["mean_rel"],z["dt"],z["nu"],z["sign"],z["force"]))
    winner={k:ordered[0][k] for k in ("dt","nu","sign","force")}
    return winner,ordered


def confirm(raw,c,ids=CONFIRM):
    """Confirm on eight disjoint training rows, three consecutive intervals.

    Two fixed RK4 steps (not caps) chosen by exact interval subdivision;
    both explicitly checked against the stability policy at each start.
    """
    s=model(64,c);mid=model(48,c);dt=c["dt"]
    records=[]
    def fixed(s,w,duration,count):
        h=duration/count
        for _ in range(count):
            if s.stable_dt(w,h)<h*(1-1e-12):
                raise ValueError("fixed refinement step violates stability bound")
            w=s.step(w,h)
        return w
    count=int(np.ceil(dt/.0025))
    for row,a in zip(ids,raw):
        for t in (0,1,2):
            w0=s.fft(c["sign"]*a[t]);w1=s.fft(c["sign"]*a[t+1])
            initial=s.project(w0);target=s.project(w1)
            coarse=fixed(s,initial,dt,count)
            fine=fixed(s,initial,dt,2*count)
            mid_pred=fixed(mid,transfer_grid(initial,s,mid),dt,2*count)
            norm=max(np.linalg.norm(w1),1e-12)
            records.append(dict(row=row,step=t,
              mean_fraction=float(abs(w0[0,0])/max(np.linalg.norm(w0),1e-12)),
              projection_fraction=float(np.linalg.norm(w1-target)/norm),
              forecast_rel=float(np.linalg.norm(fine-w1)/norm),
              persistence_rel=float(np.linalg.norm(w0-w1)/norm),
              temporal_rel=float(np.linalg.norm(coarse-fine)/norm),
              grid_rel=float(np.linalg.norm(mid_pred-transfer_grid(fine,s,mid))/norm),
              coarse_dt=dt/count,fine_dt=dt/(2*count)))
    gate={f"max_{k}":max(r[key] for r in records) for k,key in
          (("forecast","forecast_rel"),("projection","projection_fraction"),("mean","mean_fraction"),
           ("temporal","temporal_rel"),("grid","grid_rel"))}
    gate["beats_persistence"]=all(r["forecast_rel"]<r["persistence_rel"] for r in records)
    gate["distinct_time_steps"]=all(r["fine_dt"]<r["coarse_dt"] for r in records)
    gate["passed"]=bool(gate["max_forecast"]<.05 and gate["max_projection"]<.05 and gate["max_mean"]<.01 and
                        gate["max_temporal"]<.005 and gate["max_grid"]<.02 and gate["beats_persistence"] and gate["distinct_time_steps"])
    return dict(records=records,gate=gate)


def hash_manifest(m):
    return hashlib.sha256(json.dumps(m,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def run(path):
    tic=time.perf_counter();d=Dataset(path)
    assert len(set(TRAIN+VALIDATION+TEST))==len(TRAIN+VALIDATION+TEST)
    assert set(SCREEN).isdisjoint(CONFIRM)
    raw=d.read(SCREEN);c,table=select(raw)
    manifest=dict(screen=list(SCREEN),confirm=list(CONFIRM),train=list(TRAIN),
                  validation=list(VALIDATION),test=list(TEST),selected=c,
                  grid=dict(dt=list(DTS),nu=list(NUS),sign=list(SIGNS),force=list(FORCES)),
                  selection_rule="minimum N32 mean resolved first-interval relative error; deterministic ties",
                  alpha=ALPHA,gamma=GAMMA)
    lock=dict(manifest=manifest,sha256=hash_manifest(manifest))
    print("CONVENTION_LOCK",json.dumps(lock),flush=True)
    print("SCREEN_TOP",json.dumps(table[:12]),flush=True)
    con=confirm(d.read(CONFIRM),c)
    print("CONFIRM",json.dumps(con),flush=True)
    result=dict(provenance=dict(url=URL,revision=REVISION,sha256=d.sha,license="MIT per dataset card",
                                bytes=Path(path).stat().st_size,rows=d.file.metadata.num_rows),
                convention_lock=lock,screen=table,confirmation=con,
                status="blocked_confirmation",qualification=dict(records=con["records"],gate=con["gate"]))
    if not con["gate"]["passed"]:
        return result
    # All model and observation statistics learned only from training. Sign maps
    # the stored scalar to the chosen dynamical convention; no raw values changed on disk.
    state=ConfiguredState(c);fit=fit_prior(state,c["sign"]*d.read(TRAIN))
    z=[simplex(state.ncoef,SEED+t) for t in range(STEPS-1)]
    cfg=dict(convention_lock=lock,noise_std=fit["sigma"],training_velocity_rms=fit["scale"],
             model_n=16,reference_n=64,state_dimension=state.ncoef,quadrature_members=state.ncoef+1,
             budgets=[8,24],frames=STEPS,python=platform.python_version(),numpy=np.__version__)
    result["assimilation_lock"]=dict(manifest=cfg,sha256=hash_manifest(cfg))
    print("ASSIMILATION_LOCK",json.dumps(result["assimilation_lock"]),flush=True)
    for name,ids in (("validation",VALIDATION),("test",TEST)):
        data=c["sign"]*d.read(ids)
        rows=[r for i,a in zip(ids,data) for b in (8,24) for r in trial(state,fit,a,i,b,z)]
        summary,pairs=summarize(rows,ids)
        result[name]=dict(summary=summary,paired=pairs,records=rows)
    final=next(r for r in result["test"]["summary"] if r["budget"]==24 and r["step"]==STEPS-1 and r["phase"]=="analysis" and r["model"]=="hybrid")
    pair=result["test"]["paired"]
    rmse=next(r for r in pair if r["budget"]==24 and r["reference"]=="open_loop" and r["metric"]=="full_rmse")
    nlpd=next(r for r in pair if r["budget"]==24 and r["reference"]=="snapshot" and r["metric"]=="full_nlpd")
    result["gate"]=dict(coverage=all(.85<=final[k]<=.95 for k in ("full_coverage90","resolved_coverage90")),
                       improves_open_loop=rmse["ci95"][1]<0,improves_snapshot_nlpd=nlpd["ci95"][1]<0)
    result["gate"]["passed"]=all(result["gate"].values())
    result["status"]="held_out_complete"
    result["elapsed_seconds"]=time.perf_counter()-tic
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
