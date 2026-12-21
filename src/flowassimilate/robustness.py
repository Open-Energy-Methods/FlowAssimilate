"""G4c: longer external forecasts, observation outages and noise shift.

Fresh validation/test IDs; no use of previously inspected held-out trajectories.
"""
import argparse,json,time,platform
from pathlib import Path
import numpy as np
from scipy.special import ndtr,ndtri
from .fno_canonical import Canonical,SHA256,REVISION
from .fno_external import fields,TRAIN
from .fno_convention import ConfiguredState,hash_manifest
from .ensemble import etkf
from .hybrid import simplex,forecast,condition,marginal_variance
from .sequential import scores
from .geometry import sensor_sites, standardized_noise
from .student_update import student_condition

FRAMES=20
VAL=tuple(range(912,924))
TEST=tuple(range(1024,1048))
SEED=20261218
PHYSICS=dict(dt=1.,nu=1e-5,sign=1.,force=.1)
SCENARIOS=("nominal","outage","known_noise","unknown_noise")
LEVELS=(50,80,90,95)
# (spectral replenishment, process multiplier, covariance multiplier)
CANDIDATES=((.025,1.,1.),(.005,1.,1.),(.001,1.,1.),(.005,.5,1.),
            (.005,1.,.85),(.025,1.,.85))
MODELS=("frozen","selected","enkf","snapshot","open_loop")
METRICS=("full_rmse","resolved_rmse","normalized_full_rmse","full_nlpd","resolved_nlpd",
         "full_width90","resolved_width90","energy","enstrophy","truth_resolved_energy",
         "truth_resolved_enstrophy","divergence_rms")+tuple(f"{k}_coverage{l}" for k in ("full","resolved") for l in LEVELS)


class FastState(ConfiguredState):
    """Same integrator, larger adaptive cap checked on training before selection."""
    def evolve(self,x,duration=None,cap=.1):
        return super().evolve(x,duration,cap)


def read(d,ids):
    a=np.moveaxis(np.asarray(d.u[list(ids)],float),-1,1)
    if a.shape!=(len(ids),FRAMES,64,64) or not np.isfinite(a).all():
        raise ValueError("invalid requested data")
    return a


def fit_prior(state,raw):
    x,f=fields(raw,state);residual=f-x@state.H.T
    mean=x.mean(0);var=np.mean((x-mean)**2,axis=0)
    q=[];bias=[]
    for t in range(FRAMES-1):
        e=x[:,t+1]-state.evolve(x[:,t])
        bias.append(e.mean(0));q.append(np.mean((e-e.mean(0))**2,axis=0))
    # Preserve G4b noise definition: first six training frames.
    scale=float(np.sqrt(np.mean(f[:,:6]**2)))
    return dict(mean=mean,var=var,q=np.array(q),bias=np.array(bias),
                residual=residual-residual.mean(0),resmean=residual.mean(0),
                sigma=.15*scale,scale=scale),x


def qualify_cap(state,x):
    """Compare adaptive caps on early/mid/late training states, plus sigma cloud."""
    errors=[]
    for t in (0,5,10,18):
        a=x[:8,t]
        for kind,b in (("truth",a),("cloud",np.concatenate((a,2*a-a.mean(0)),axis=0))):
            fast=state.evolve(b,cap=.1);slow=state.evolve(b,cap=.025)
            n=np.maximum(np.linalg.norm(slow,axis=1),1e-12)
            errors.append(dict(step=t,kind=kind,max_relative=float(np.max(np.linalg.norm(fast-slow,axis=1)/n))))
    return dict(records=errors,max_relative=max(x["max_relative"] for x in errors),
                passed=all(x["max_relative"]<1e-4 for x in errors))


def schedule(scenario,t):
    """(available, true noise multiplier, assumed noise multiplier)."""
    if scenario not in SCENARIOS or not 0<=t<FRAMES:raise ValueError("invalid schedule")
    if scenario=="outage" and 12<=t<=16:return False,1.,1.
    if t>=8 and scenario in ("known_noise","unknown_noise"):
        return True,2.,2. if scenario=="known_noise" else 1.
    return True,1.,1.


def observation_setup(state,fit,full,case,budget,geometry=None,noise_family=None):
    rng=np.random.default_rng(SEED+case)
    # Nested sites and noise draws across budgets, common across all scenarios.
    sites=rng.permutation(state.solver.n**2)[:budget]
    if geometry is not None:
        sites=sensor_sites(state.solver.n,budget,geometry,SEED+case)
    obs=(2*sites[:,None]+np.arange(2)).ravel()
    unobs=np.setdiff1d(np.arange(state.H.shape[0]),obs)
    eps=rng.standard_normal((FRAMES,48))[:,:2*budget]
    if noise_family is not None:
        eps=standardized_noise(FRAMES,24,noise_family,SEED+case+100000)[:,:2*budget]
    init=fit["mean"][0]+rng.standard_normal((64,state.ncoef))*np.sqrt(fit["var"][0])
    noise=rng.standard_normal((FRAMES-1,64,state.ncoef))*np.sqrt(fit["q"][:,None,:])
    cov=[]
    for t in range(FRAMES):
        a=fit["residual"][:,t][:,obs]
        c=a.T@a/len(a);cov.append(.5*c+.5*np.diag(np.diag(c)))
    return dict(obs=obs,unobs=unobs,h=state.H[obs],eps=eps,init=init,noise=noise,
                cov=cov,full=full,extra=np.mean(fit["residual"]**2,axis=0))


def observation(fit,setup,scenario,t):
    available,true,assumed=schedule(scenario,t)
    obs=setup["obs"]
    y=setup["full"][t,obs]+true*fit["sigma"]*setup["eps"][t]-fit["resmean"][t,obs]
    rho=setup.get("assumed_rho",0.)
    if not 0<=rho<1: raise ValueError("invalid assumed correlation")
    noise_cov=(1-rho)*np.eye(len(obs))+rho*np.ones((len(obs),len(obs)))
    if "calibrated_noise_cov" in setup:
        C=np.asarray(setup["calibrated_noise_cov"],float)
        if C.shape!=(len(obs),len(obs)) or not np.isfinite(C).all() or not np.allclose(C,C.T):
            raise ValueError("invalid calibration covariance")
        np.linalg.cholesky(C)
        r=assumed**2*C+setup["cov"][t]
    else:
        r=(assumed*fit["sigma"])**2*noise_cov+setup["cov"][t]
    return available,y,r


def calibrated_scores(state,mean,var,x,full,extra,unobs):
    s=scores(state,mean,var,x,full,unobs,extra)
    pred=state.H@mean
    for name,target,v in (("resolved",state.H@x,var),("full",full,var+extra)):
        z=(target-pred)[unobs]/np.sqrt(np.maximum(v[unobs],1e-10))
        for l in LEVELS:s[f"{name}_coverage{l}"]=float(np.mean(abs(z)<=ndtri((1+l/100)/2)))
        s[f"{name}_pit"]=np.histogram(ndtr(z),bins=np.linspace(0,1,11))[0].tolist()
        s[f"{name}_z2"]=float(np.mean(z*z))
    return s


def evaluate(state,fit,x,full,case,budget,z,scenario,model,candidate,setup):
    """Each record is a genuine forecast or actual observation-conditioned analysis."""
    rows=[];count=0;last=None
    h=setup["h"];unobs=setup["unobs"]
    extra=setup["extra"];alpha,gamma,beta=candidate
    ens=setup["init"].copy()
    m=fit["mean"][0].copy();p=np.diag(fit["var"][0])
    def record(t,phase,m,v,nis,seconds):
        s=calibrated_scores(state,m,v,x[t],full[t]-fit["resmean"][t],extra[t],unobs)
        s["normalized_full_rmse"]=s["full_rmse"]/fit["scale"]
        rows.append(dict(row=case,budget=budget,scenario=scenario,model=model,step=t,
                         phase=phase,lead=t-last if last is not None else None,
                         scalar_measurements=count,nis=nis,seconds=seconds,**s))
    for t in range(FRAMES):
        available,y,r=observation(fit,setup,scenario,t)
        if model=="snapshot":
            if not available:continue
            tic=time.perf_counter()
            m,p,nis=condition(fit["mean"][t],np.diag(fit["var"][t]),h,y,r)
            count=2*budget;last=t
            record(t,"analysis",m,marginal_variance(state.H,p),nis,time.perf_counter()-tic)
            continue
        if t:
            tic=time.perf_counter()
            if model=="enkf":
                ens=state.evolve(ens)+fit["bias"][t-1]+setup["noise"][t-1]
                m=ens.mean(0);v=(ens@state.H.T).var(0,ddof=1)
            else:
                m,p=forecast(state,m,p,z[t-1],fit["var"][t],fit["q"][t-1],alpha,gamma)
                m+=fit["bias"][t-1];p*=beta
                v=marginal_variance(state.H,p)
            record(t,"forecast",m,v,None,time.perf_counter()-tic)
        update=available and (model!="open_loop" or t<=5)
        if not update:continue
        tic=time.perf_counter()
        if model=="enkf":
            ens,nis=etkf(ens,h,y,r)
            m=ens.mean(0);v=(ens@state.H.T).var(0,ddof=1)
        elif setup.get("student_nu") is not None:
            _,_,assumed=schedule(scenario,t)
            C=setup["cov"][t]
            V=r-C
            if not np.allclose(V,np.diag(np.diag(V)),rtol=1e-10,atol=1e-15):
                raise ValueError("Student-t update requires independent measurement channels")
            m,p,diagnostics=student_condition(m,p,h,y,np.diag(V),C,
                nu=setup["student_nu"])
            nis=diagnostics["effective_nis"]
            v=marginal_variance(state.H,p)
        else:
            m,p,nis=condition(m,p,h,y,r)
            v=marginal_variance(state.H,p)
        count+=2*budget;last=t
        record(t,"analysis",m,v,nis,time.perf_counter()-tic)
        if setup.get("student_nu") is not None and model!="enkf":
            rows[-1]["student_diagnostics"]=diagnostics
    return rows


def candidate_table(records):
    out=[]
    for i,c in enumerate(CANDIDATES):
        rr=[r for r in records if r["model"]==str(i) and r["step"]>=6]
        groups={}
        for scenario,phase in (("nominal","forecast"),("nominal","analysis"),("outage","forecast"),("outage","analysis")):
            g=[r for r in rr if r["scenario"]==scenario and r["phase"]==phase]
            groups[scenario+"_"+phase]=dict(
                full=float(np.mean([r["full_coverage90"] for r in g])),
                resolved=float(np.mean([r["resolved_coverage90"] for r in g])),
                nlpd=float(np.mean([r["full_nlpd"] for r in g])))
        score=float(np.mean([g["nlpd"] for g in groups.values()]))
        eligible=all(.85<=v[k]<=.95 for v in groups.values() for k in ("full","resolved"))
        out.append(dict(index=i,candidate=list(c),groups=groups,mean_nlpd=score,eligible=eligible))
    return out


def select(table):
    feasible=[r for r in table if r["eligible"]]
    return min(feasible or table,key=lambda r:(r["mean_nlpd"],r["index"])),bool(feasible)


def summarize(rows,ids):
    groups={}
    for r in rows:groups.setdefault((r["budget"],r["scenario"],r["model"],r["step"],r["phase"]),[]).append(r)
    idx=np.random.default_rng(SEED+100).integers(0,len(ids),(2000,len(ids)))
    summary=[]
    for (b,s,m,t,p),rr in sorted(groups.items()):
        rr=sorted(rr,key=lambda r:r["row"])
        assert [r["row"] for r in rr]==sorted(ids)
        a=dict(budget=b,scenario=s,model=m,step=t,phase=p,lead=rr[0]["lead"],scalar_measurements=rr[0]["scalar_measurements"])
        for k in METRICS+("full_z2","resolved_z2","seconds"):
            v=np.array([r[k] for r in rr]);a[k]=float(v.mean())
            if k!="seconds":a[k+"_ci95"]=np.quantile(v[idx].mean(1),[.025,.975]).tolist()
        for k in ("full_pit","resolved_pit"):
            hist=np.sum([r[k] for r in rr],axis=0);a[k]=(hist/hist.sum()).tolist()
        ns=[r["nis"] for r in rr if r["nis"] is not None]
        a["nis"]=float(np.mean(ns)) if ns else None
        summary.append(a)
    return summary


def aggregate(rows,ids):
    """Aggregate within trajectory first; equal weighting of time points."""
    idx=np.random.default_rng(SEED+101).integers(0,len(ids),(2000,len(ids)))
    groups={}
    for r in rows:
        t=r["step"]
        if t<6:continue
        groups.setdefault((r["budget"],r["scenario"],r["model"],r["phase"],r["row"]),[]).append(r)
    out=[];pairs=[]
    for b in (8,24):
        for s in SCENARIOS:
            for p in ("forecast","analysis"):
                def vector(m,k,common=None):
                    v=[]
                    for i in ids:
                        a=groups.get((b,s,m,p,i),[])
                        if common is not None:a=[r for r in a if r["step"] in common]
                        if not a:return None
                        v.append(np.mean([r[k] for r in a]))
                    return np.array(v)
                for m in MODELS:
                    if vector(m,"full_rmse") is None:continue
                    a=dict(budget=b,scenario=s,model=m,phase=p)
                    for k in METRICS:
                        v=vector(m,k);a[k]=float(v.mean())
                        a[k+"_ci95"]=np.quantile(v[idx].mean(1),[.025,.975]).tolist()
                    out.append(a)
                for ref in ("frozen","enkf","snapshot","open_loop"):
                    common=set(r["step"] for r in groups.get((b,s,"selected",p,ids[0]),[]))&set(r["step"] for r in groups.get((b,s,ref,p,ids[0]),[]))
                    if not common:continue
                    for k in ("full_rmse","full_nlpd","resolved_nlpd"):
                        d=vector("selected",k,common)-vector(ref,k,common)
                        pairs.append(dict(budget=b,scenario=s,phase=p,reference=ref,metric=k,
                            steps=sorted(common),difference=float(d.mean()),ci95=np.quantile(d[idx].mean(1),[.025,.975]).tolist()))
    return out,pairs


def prepare(path):
    d=Canonical(path);state=FastState(PHYSICS)
    assert len(set(TRAIN+VAL+TEST))==len(TRAIN+VAL+TEST)
    assert not set(VAL+TEST).intersection(tuple(range(900,912))+tuple(range(1000,1024)))
    fit,x=fit_prior(state,read(d,TRAIN))
    cap=qualify_cap(state,x)
    print("CAP",json.dumps(cap),flush=True)
    if not cap["passed"]:raise RuntimeError("coarse cap verification failed")
    z=[simplex(state.ncoef,SEED+t) for t in range(FRAMES-1)]
    return d,state,fit,cap,z


def validate(d,state,fit,cap,z):
    xv,fv=fields(read(d,VAL),state)
    val=[]
    for case,x,f in zip(VAL,xv,fv):
        setup=observation_setup(state,fit,f,case,24)
        for i,c in enumerate(CANDIDATES):
            for sc in ("nominal","outage"):
                val.extend(evaluate(state,fit,x,f,case,24,z,sc,str(i),c,setup))
    table=candidate_table(val);winner,eligible=select(table)
    manifest=dict(train=list(TRAIN),validation=list(VAL),test=list(TEST),frames=FRAMES,
                  scenarios=list(SCENARIOS),candidates=[list(c) for c in CANDIDATES],
                  selection=winner,validation_guardrail=eligible,validation_table=table,
                  source_sha256=d.sha,source_revision=REVISION,physics=PHYSICS,seed=SEED,
                  noise_std=fit["sigma"],training_scale=fit["scale"],cap=cap,
                  rule="minimum equally weighted late-time full NLPD across nominal/outage forecast/analysis among coverage-eligible candidates; fallback minimum NLPD")
    lock=dict(manifest=manifest,sha256=hash_manifest(manifest))
    return lock,val


def evaluate_test(d,state,fit,z,lock,ids):
    winner=lock["manifest"]["selection"]
    if not ids or len(set(ids))!=len(ids) or not set(ids)<=set(TEST):
        raise ValueError("invalid test row subset")
    xt,ft=fields(read(d,ids),state);records=[]
    for case,x,f in zip(ids,xt,ft):
        for b in (8,24):
            setup=observation_setup(state,fit,f,case,b)
            for sc in SCENARIOS:
                for m,c in (("frozen",CANDIDATES[0]),("selected",winner["candidate"]),
                            ("enkf",CANDIDATES[0]),("snapshot",CANDIDATES[0]),("open_loop",CANDIDATES[0])):
                    records.extend(evaluate(state,fit,x,f,case,b,z,sc,m,c,setup))
        print("TEST_ROW",case,flush=True)
    return records


def finalize(lock,val,records,elapsed):
    eligible=lock["manifest"]["validation_guardrail"]
    summary=summarize(records,TEST);agg,pairs=aggregate(records,TEST)
    selected=[r for r in agg if r["budget"]==24 and r["model"]=="selected" and r["scenario"] in ("nominal","outage")]
    cov=all(.85<=r[k]<=.95 for r in selected for k in ("full_coverage90","resolved_coverage90"))
    p=[r for r in pairs if r["budget"]==24 and r["scenario"]=="nominal" and r["phase"]=="forecast" and r["reference"]=="frozen" and r["metric"]=="full_nlpd"][0]
    gate=dict(validation_guardrail=eligible,test_late_coverage=cov,
              nominal_forecast_nlpd_improves=p["difference"]<0,
              nominal_forecast_nlpd_ci_below_zero=p["ci95"][1]<0)
    gate["passed"]=eligible and cov and gate["nominal_forecast_nlpd_improves"]
    return dict(lock=lock,config=dict(python=platform.python_version(),numpy=np.__version__,elapsed_seconds=elapsed),
                gate=gate,validation_records=val,records=records,summary=summary,aggregate=agg,paired=pairs)


def run(path,lock_path):
    start=time.perf_counter();d,state,fit,cap,z=prepare(path)
    lock,val=validate(d,state,fit,cap,z)
    lock_path=Path(lock_path);lock_path.parent.mkdir(parents=True,exist_ok=True)
    lock_path.write_text(json.dumps(lock,indent=2,allow_nan=False)+"\n")
    print("LOCK",json.dumps(lock),flush=True)
    records=evaluate_test(d,state,fit,z,lock,TEST)
    return finalize(lock,val,records,time.perf_counter()-start)


def report(result):
    print("CONFIG",json.dumps(result["config"]))
    print("GATE",json.dumps(result["gate"]))
    for r in result["aggregate"]:
        print("AGG",json.dumps({k:r[k] for k in ("budget","scenario","phase","model","full_rmse","full_nlpd","full_coverage90","resolved_coverage90","full_width90")}))
    for r in result["summary"]:
        if r["model"] in ("selected","frozen") and r["step"] in (5,12,16,17,19):
            print("RESULT",json.dumps({k:r[k] for k in ("budget","scenario","phase","model","step","lead","scalar_measurements","full_rmse","full_nlpd","full_coverage90","resolved_coverage90","full_width90","nis")}))
    for r in result["paired"]:
        if r["reference"] in ("frozen","enkf","snapshot","open_loop") and r["metric"] in ("full_rmse","full_nlpd"):
            print("PAIR",json.dumps(r))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("file",type=Path)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--lock",type=Path,required=True)
    a=p.parse_args();result=run(a.file,a.lock)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,allow_nan=False)+"\n")
    report(result)


if __name__=="__main__":
    main()
