"""Training-only discrepancy, sequential ensemble assimilation, paired tests."""
import argparse,json,platform,time
from pathlib import Path
import numpy as np
from .navier_stokes import PeriodicNS,initial_state,transfer_grid
from .dynamics_study import trajectory,snapshot
from .ensemble import FourierState,etkf,gaussian_snapshot,isotropic_pairs

TIMES=np.linspace(0,1,11)
SIGMA=.15
TRAIN_SEEDS=tuple(range(31000,31048))
TEST_SEEDS=tuple(range(32000,32032))
PRIMARY=64


def truth_data(fine,state,seed):
    ws,_=trajectory(fine,initial_state(fine,seed),TIMES,.005)
    x=np.array([state.pack(transfer_grid(w,fine,state.solver)) for w in ws])
    full=np.array([snapshot(fine,w).reshape(-1) for w in ws])
    return x,full


def train(fine,state,seeds):
    if not seeds or len(set(seeds))!=len(seeds):
        raise ValueError("unique nonempty training seeds required")
    xs,full=[],[]
    for seed in seeds:
        x,f=truth_data(fine,state,seed)
        xs.append(x);full.append(f)
    xs=np.array(xs);full=np.array(full)
    residual=full-xs@state.H.T
    var=np.array([isotropic_pairs(xs[:,t]) for t in range(len(TIMES))])
    # One-step closure increments learned ONLY from projected training truth.
    # Independent Gaussian innovations, zero mean, diagonal in Fourier coordinates.
    q=[]
    for t in range(len(TIMES)-1):
        err=xs[:,t+1]-state.evolve(xs[:,t])
        q.append(isotropic_pairs(err))
    return dict(var=var,q=np.array(q),residual=residual)


def observation_covariance(residual,obs,representativeness=True):
    r=SIGMA**2*np.eye(len(obs))
    if representativeness:
        a=residual[:,obs]
        second=a.T@a/len(a)
        r+=.5*second+.5*np.diag(np.diag(second))
    return r


def ensemble_prediction(x,H):
    pred=x@H.T
    return x.mean(0),pred.var(0,ddof=1)


def scores(state,mean,var,truth_x,truth_full,unobserved,extra_var):
    h=state.H
    m=h@mean
    truth_resolved=h@truth_x
    out={}
    for name,target,v in (("resolved",truth_resolved,var),
                          ("full",truth_full,var+extra_var)):
        e=(target-m)[unobserved]
        v=np.maximum(v[unobserved],1e-10)
        z=e/np.sqrt(v)
        out[name+"_rmse"]=float(np.sqrt(np.mean(e**2)))
        out[name+"_coverage90"]=float(np.mean(abs(z)<=1.6448536269514722))
        out[name+"_width90"]=float(2*1.6448536269514722*np.mean(np.sqrt(v)))
        out[name+"_nlpd"]=float(np.mean(.5*(np.log(2*np.pi*v)+z*z)))
    w=state.unpack(mean);wt=state.unpack(truth_x)
    e,z,_=state.solver.invariants(w);et,zt,_=state.solver.invariants(wt)
    out.update(energy=e,enstrophy=z,truth_resolved_energy=et,truth_resolved_enstrophy=zt,
               divergence_rms=state.solver.divergence_rms(w))
    return out


def evaluate(state,fit,truth_x,truth_full,seed,budget,trial,sensitivity=True):
    rng=np.random.default_rng(seed)
    n=state.solver.n
    sites=rng.permutation(n*n)[:budget]
    obs=(2*sites[:,None]+np.arange(2)).ravel()
    unobs=np.setdiff1d(np.arange(2*n*n),obs)
    h=state.H[obs]
    y=truth_full[:,obs]+SIGMA*rng.standard_normal((len(TIMES),len(obs)))
    # Common random numbers, nested ensembles. No target truth used in estimation.
    init=rng.standard_normal((96,state.ncoef))*np.sqrt(fit["var"][0])
    innovations=rng.standard_normal((len(TIMES)-1,96,state.ncoef))*np.sqrt(fit["q"][:,None,:])
    r=[observation_covariance(fit["residual"][:,t],obs) for t in range(len(TIMES))]
    r0=SIGMA**2*np.eye(len(obs))
    extra=np.mean(fit["residual"]**2,axis=0)
    configs=[("enkf",PRIMARY,True,True,1.),("no_discrepancy",PRIMARY,False,False,1.),
             ("R_only",PRIMARY,True,False,1.),("open_loop",PRIMARY,True,True,1.),
             ("persistence",PRIMARY,True,False,1.)]
    if sensitivity:
        configs += [("enkf24",24,True,True,1.),("enkf96",96,True,True,1.),
                    ("inflated",PRIMARY,True,True,1.05)]
    rows=[];examples={}
    def append(name,t,phase,mean,var,represent,nis,seconds,measurements):
        s=scores(state,mean,var,truth_x[t],truth_full[t],unobs,
                 extra[t] if represent else np.zeros_like(extra[t]))
        rows.append(dict(trial=trial,budget=budget,step=t,time=float(TIMES[t]),model=name,
                         phase=phase,nis=nis,seconds=seconds,scalar_measurements=measurements,**s))
        if trial==0 and t==len(TIMES)-1 and phase=="analysis":
            examples[name]=dict(mean=(state.H@mean).tolist(),
                                std=np.sqrt(var+(extra[t] if represent else 0)).tolist())
    for name,m,use_r,use_q,infl in configs:
        x=init[:m].copy()
        for t in range(len(TIMES)):
            tic=time.perf_counter()
            if t>0 and name!="persistence":
                x=state.evolve(x)
                if use_q:x+=innovations[t-1,:m]
            if t>0:
                mean,var=ensemble_prediction(x,state.H)
                append(name,t,"forecast",mean,var,use_r,None,time.perf_counter()-tic,
                       2*budget*(1 if name in ("open_loop","persistence") else t))
            tic=time.perf_counter()
            update=t==0 or name not in ("open_loop","persistence")
            nis=None
            if update:
                x,nis=etkf(x,h,y[t],r[t] if use_r else r0,inflation=infl)
            mean,var=ensemble_prediction(x,state.H)
            append(name,t,"analysis",mean,var,use_r,nis,time.perf_counter()-tic,
                   2*budget*(t+1 if name not in ("open_loop","persistence") else 1))
    for t in range(len(TIMES)):
        tic=time.perf_counter()
        mean,var=gaussian_snapshot(fit["var"][t],h,y[t],r[t],state.H)
        append("snapshot",t,"analysis",mean,var,True,None,time.perf_counter()-tic,2*budget)
    return rows,dict(sites=sites.tolist(),truth=truth_full[-1].tolist(),
                     resolved_truth=(state.H@truth_x[-1]).tolist(),models=examples)


def run(ntrain=24,trials=12,budgets=(8,24),seed=20261215):
    if not 2<=ntrain<=len(TRAIN_SEEDS) or not 1<=trials<=len(TEST_SEEDS):
        raise ValueError("invalid study size")
    if not budgets or len(set(budgets))!=len(budgets) or min(budgets)<1 or max(budgets)>=576:
        raise ValueError("invalid sensor budget")
    start=time.perf_counter()
    fine=PeriodicNS(96,.01);state=FourierState(PeriodicNS(24,.01))
    train_seeds=TRAIN_SEEDS[:ntrain];test_seeds=TEST_SEEDS[:trials]
    assert set(train_seeds).isdisjoint(test_seeds)
    fit=train(fine,state,train_seeds)
    train_seconds=time.perf_counter()-start
    records=[];examples={}
    for i,case in enumerate(test_seeds):
        x,f=truth_data(fine,state,case)
        for budget in budgets:
            rows,ex=evaluate(state,fit,x,f,seed+i,budget,i,budget==max(budgets))
            records.extend(rows)
            if i==0:examples[str(budget)]=ex
    keys=("resolved_rmse","resolved_coverage90","resolved_width90","resolved_nlpd",
          "full_rmse","full_coverage90","full_width90","full_nlpd","energy",
          "enstrophy","truth_resolved_energy","truth_resolved_enstrophy","divergence_rms","seconds")
    idx=np.random.default_rng(seed+100).integers(0,trials,(2000,trials))
    grouped={}
    for x in records:grouped.setdefault((x["budget"],x["step"],x["phase"],x["model"]),[]).append(x)
    summary=[];paired=[]
    for (budget,step,phase,model),rows in sorted(grouped.items()):
        row=dict(budget=budget,step=step,time=float(TIMES[step]),phase=phase,model=model,
                 scalar_measurements=rows[0]["scalar_measurements"])
        for key in keys:
            a=np.array([r[key] for r in rows])
            row[key]=float(a.mean())
            if key!="seconds":row[key+"_ci95"]=np.quantile(a[idx].mean(1),[.025,.975]).tolist()
        values=[r["nis"] for r in rows if r["nis"] is not None]
        row["nis"]=float(np.mean(values)) if values else None
        summary.append(row)
        if model=="enkf":
            for ref in ("open_loop","snapshot","persistence","no_discrepancy","R_only"):
                others=grouped.get((budget,step,phase,ref))
                if others is None:continue
                for key in ("full_rmse","resolved_rmse","full_nlpd","resolved_nlpd"):
                    d=np.array([a[key]-b[key] for a,b in zip(rows,others)])
                    paired.append(dict(budget=budget,step=step,phase=phase,reference=ref,metric=key,
                                  difference=float(d.mean()),ci95=np.quantile(d[idx].mean(1),[.025,.975]).tolist()))
    return dict(config=dict(ntrain=ntrain,trials=trials,budgets=list(budgets),seed=seed,
                     train_seeds=list(train_seeds),test_seeds=list(test_seeds),noise_std=SIGMA,
                     ensemble_size=PRIMARY,truth_n=96,model_n=24,state_dimension=state.ncoef,
                     python=platform.python_version(),numpy=np.__version__,train_seconds=train_seconds,
                     elapsed_seconds=time.perf_counter()-start),
                training=dict(omitted_component_rms=np.sqrt(np.mean(fit["residual"]**2,axis=(0,2))).tolist(),
                              process_state_rms=np.sqrt(np.mean(fit["q"],axis=1)).tolist()),
                summary=summary,paired=paired,records=records,examples=examples)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train",type=int,default=24);p.add_argument("--trials",type=int,default=12)
    p.add_argument("--output",type=Path,default=Path("results/sequential.json"))
    a=p.parse_args();result=run(a.train,a.trials)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,allow_nan=False)+"\n",encoding="utf-8")
    print("CONFIG",json.dumps(result["config"]))
    print("TRAINING",json.dumps(result["training"]))
    for r in result["summary"]:
        if r["step"] in (0,5,10) and (r["phase"]=="analysis" or r["model"]=="enkf"):
            print("RESULT",json.dumps({k:r[k] for k in ("budget","step","phase","model","full_rmse","resolved_rmse",
                "full_coverage90","resolved_coverage90","full_nlpd","resolved_nlpd","full_width90","nis",
                "scalar_measurements","energy","enstrophy","truth_resolved_energy","truth_resolved_enstrophy","divergence_rms","seconds")}))
    for r in result["paired"]:
        if r["step"]==10 and r["phase"]=="analysis":print("PAIRED",json.dumps(r))


if __name__=="__main__":
    main()
