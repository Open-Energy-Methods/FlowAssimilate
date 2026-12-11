"""G3c: validation-only hybrid covariance selection, fresh locked test."""
import argparse,hashlib,json,platform,time
from pathlib import Path
import numpy as np
from .navier_stokes import PeriodicNS
from .ensemble import FourierState
from .sequential import TIMES,SIGMA,train,truth_data,evaluate,scores,observation_covariance
from .hybrid import simplex,condition,marginal_variance,forecast

TRAIN=tuple(range(31000,31048))
VALIDATION=tuple(range(33000,33024))
TEST=tuple(range(34000,34048))
CANDIDATES=((0.,0.),(0.,1.),(.025,1.),(.05,1.),(.10,1.),(.20,1.),(.05,0.),(.10,0.))
BASELINES=("enkf","enkf96","R_only","no_discrepancy","open_loop","snapshot","persistence","inflated")
SEED=20261216
KEYS=("full_rmse","resolved_rmse","full_coverage90","resolved_coverage90",
      "full_nlpd","resolved_nlpd","full_width90","resolved_width90",
      "energy","enstrophy","truth_resolved_energy","truth_resolved_enstrophy","divergence_rms","seconds")


def candidate_name(alpha,gamma):
    return f"a{alpha:g}_q{gamma:g}"


def obs_data(state,fit,full,seed,budget):
    rng=np.random.default_rng(seed)
    sites=rng.permutation(state.solver.n**2)[:budget]
    obs=(2*sites[:,None]+np.arange(2)).ravel()
    unobs=np.setdiff1d(np.arange(state.H.shape[0]),obs)
    y=full[:,obs]+SIGMA*rng.standard_normal((len(TIMES),len(obs)))
    h=state.H[obs]
    r=[observation_covariance(fit["residual"][:,t],obs) for t in range(len(TIMES))]
    extra=np.mean(fit["residual"]**2,axis=0)
    return sites,unobs,h,y,r,extra


def hybrid_trial(state,fit,x,full,seed,budget,trial,alpha,gamma,z,name="hybrid"):
    sites,unobs,h,y,r,extra=obs_data(state,fit,full,seed,budget)
    mean=np.zeros(state.ncoef);p=np.diag(fit["var"][0])
    rows=[];example={}
    def append(t,phase,nis,seconds):
        var=marginal_variance(state.H,p)
        sc=scores(state,mean,var,x[t],full[t],unobs,extra[t])
        rows.append(dict(trial=trial,budget=budget,step=t,time=float(TIMES[t]),model=name,
                         phase=phase,nis=nis,seconds=seconds,
                         scalar_measurements=2*budget*(t+(phase=="analysis")),**sc))
        if trial==0 and t==10 and phase=="analysis":
            example.update(mean=(state.H@mean).tolist(),std=np.sqrt(var+extra[t]).tolist())
    for t in range(len(TIMES)):
        if t:
            tic=time.perf_counter()
            mean,p=forecast(state,mean,p,z[t-1],fit["var"][t],fit["q"][t-1],alpha,gamma)
            append(t,"forecast",None,time.perf_counter()-tic)
        tic=time.perf_counter()
        mean,p,nis=condition(mean,p,h,y[t],r[t])
        append(t,"analysis",nis,time.perf_counter()-tic)
    return rows,example


def validation_summary(rows,candidates):
    result=[]
    for a,g in candidates:
        name=candidate_name(a,g)
        subset=[r for r in rows if r["model"]==name and r["phase"]=="analysis"]
        final=[r for r in subset if r["step"]==10]
        rec=dict(name=name,alpha=a,gamma=g,
                 mean_nlpd=float(np.mean([r["full_nlpd"] for r in subset])),
                 final_full_coverage=float(np.mean([r["full_coverage90"] for r in final])),
                 final_resolved_coverage=float(np.mean([r["resolved_coverage90"] for r in final])),
                 final_rmse=float(np.mean([r["full_rmse"] for r in final])))
        rec["eligible"]=all(.85<=rec[k]<=.95 for k in ("final_full_coverage","final_resolved_coverage"))
        result.append(rec)
    return result


def choose(table):
    eligible=[r for r in table if r["eligible"]]
    # Deterministic fallback, explicitly flagged; no test score used.
    return min(eligible or table,key=lambda r:(r["mean_nlpd"],r["alpha"],r["gamma"])),bool(eligible)


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def summarize(records,n,seed):
    idx=np.random.default_rng(seed).integers(0,n,(2000,n))
    grouped={}
    for x in records:
        grouped.setdefault((x["budget"],x["step"],x["phase"],x["model"]),[]).append(x)
    summary=[]
    for (budget,step,phase,model),rows in sorted(grouped.items()):
        rows=sorted(rows,key=lambda r:r["trial"])
        assert [r["trial"] for r in rows]==list(range(n))
        rec=dict(budget=budget,step=step,time=float(TIMES[step]),phase=phase,model=model,
                 scalar_measurements=rows[0]["scalar_measurements"])
        for k in KEYS:
            v=np.array([r[k] for r in rows])
            rec[k]=float(v.mean())
            if k!="seconds":
                rec[k+"_ci95"]=np.quantile(v[idx].mean(1),[.025,.975]).tolist()
        ns=[r["nis"] for r in rows if r["nis"] is not None]
        rec["nis"]=float(np.mean(ns)) if ns else None
        summary.append(rec)
    paired=[]
    for b in sorted(set(r["budget"] for r in records)):
        for phase in ("analysis","forecast"):
            for horizon in ("final","time_mean"):
                for ref in BASELINES:
                    if (b,10,phase,ref) not in grouped:continue
                    steps=[10] if horizon=="final" else list(range(0 if phase=="analysis" else 1,11))
                    for metric in ("full_rmse","resolved_rmse","full_nlpd","resolved_nlpd","full_coverage90","resolved_coverage90"):
                        def vector(model):
                            return np.mean([[r[metric] for r in sorted(grouped[b,t,phase,model],key=lambda r:r["trial"])] for t in steps],axis=0)
                        d=vector("hybrid")-vector(ref)
                        paired.append(dict(budget=b,phase=phase,horizon=horizon,reference=ref,metric=metric,
                                           difference=float(d.mean()),ci95=np.quantile(d[idx].mean(1),[.025,.975]).tolist()))
    return summary,paired


def run(ntrain=24,nval=12,ntest=24,budgets=(8,24),lock_path=None,candidates=CANDIDATES):
    if not 2<=ntrain<=len(TRAIN) or not 1<=nval<=len(VALIDATION) or not 1<=ntest<=len(TEST):
        raise ValueError("invalid split size")
    if not budgets or len(set(budgets))!=len(budgets) or min(budgets)<1 or max(budgets)>=576:
        raise ValueError("invalid budget")
    if not candidates or len(set(candidates))!=len(candidates):
        raise ValueError("invalid candidates")
    start=time.perf_counter()
    train_seeds,validation_seeds,test_seeds=TRAIN[:ntrain],VALIDATION[:nval],TEST[:ntest]
    assert len(set(train_seeds+validation_seeds+test_seeds))==ntrain+nval+ntest
    fine=PeriodicNS(96,.01);state=FourierState(PeriodicNS(24,.01))
    fit=train(fine,state,train_seeds)
    z=[simplex(state.ncoef,SEED+t) for t in range(10)]
    training_seconds=time.perf_counter()-start
    val=[]
    # Validation at largest predeclared budget; one selected setting for both budgets.
    for i,case in enumerate(validation_seeds):
        x,f=truth_data(fine,state,case)
        for a,g in candidates:
            rows,_=hybrid_trial(state,fit,x,f,SEED+case,max(budgets),i,a,g,z,candidate_name(a,g))
            val.extend(rows)
    table=validation_summary(val,candidates)
    winner,eligible=choose(table)
    manifest=dict(train_seeds=list(train_seeds),validation_seeds=list(validation_seeds),test_seeds=list(test_seeds),
                  budgets=list(budgets),candidates=[list(c) for c in candidates],selection=winner,
                  guardrail_met=eligible,validation_table=table,
                  rule="minimum time-mean full NLPD among final full/resolved coverage 0.85–0.95; fallback minimum NLPD",
                  seed=SEED)
    lock=dict(manifest=manifest,sha256=digest(manifest))
    if lock_path is not None:
        lock_path=Path(lock_path);lock_path.parent.mkdir(parents=True,exist_ok=True)
        lock_path.write_text(json.dumps(lock,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("LOCK",json.dumps(lock,allow_nan=False),flush=True)
    validation_seconds=time.perf_counter()-start-training_seconds
    records=[];examples={}
    # Test truth is first generated only AFTER the configuration is frozen.
    for i,case in enumerate(test_seeds):
        x,f=truth_data(fine,state,case)
        for b in budgets:
            base,ex=evaluate(state,fit,x,f,SEED+case,b,i,sensitivity=True)
            records.extend(r for r in base if r["model"] in BASELINES)
            rows,hex=hybrid_trial(state,fit,x,f,SEED+case,b,i,winner["alpha"],winner["gamma"],z)
            records.extend(rows)
            if i==0:
                ex["models"]={k:v for k,v in ex["models"].items() if k in BASELINES}
                ex["models"]["hybrid"]=hex;examples[str(b)]=ex
    summary,paired=summarize(records,ntest,SEED+500)
    b=max(budgets)
    final=next(r for r in summary if r["budget"]==b and r["step"]==10 and r["phase"]=="analysis" and r["model"]=="hybrid")
    def contrast(ref,metric,horizon):
        return next(r for r in paired if r["budget"]==b and r["phase"]=="analysis" and r["horizon"]==horizon and r["reference"]==ref and r["metric"]==metric)
    delta=contrast("enkf","full_nlpd","time_mean")
    coverage=all(.85<=final[k]<=.95 for k in ("full_coverage90","resolved_coverage90"))
    gate=dict(budget=b,validation_guardrail=eligible,final_coverage_pass=coverage,
              mean_nlpd_improvement=delta["difference"]<0,
              mean_nlpd_ci_below_zero=delta["ci95"][1]<0,
              final_rmse_vs_open_loop_ci_below_zero=contrast("open_loop","full_rmse","final")["ci95"][1]<0,
              mean_nlpd_vs_snapshot=contrast("snapshot","full_nlpd","time_mean"))
    gate["primary_pass"]=eligible and coverage and gate["mean_nlpd_improvement"]
    return dict(config=dict(ntrain=ntrain,nval=nval,ntest=ntest,budgets=list(budgets),state_dimension=state.ncoef,
                       quadrature_members=state.ncoef+1,truth_n=96,model_n=24,noise_std=SIGMA,
                       python=platform.python_version(),numpy=np.__version__,training_seconds=training_seconds,
                       validation_seconds=validation_seconds,elapsed_seconds=time.perf_counter()-start),
                lock=lock,gate=gate,validation=table,validation_records=val,summary=summary,paired=paired,
                records=records,examples=examples)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train",type=int,default=24);p.add_argument("--validation",type=int,default=12)
    p.add_argument("--test",type=int,default=24)
    p.add_argument("--output",type=Path,default=Path("results/calibration.json"))
    p.add_argument("--lock",type=Path,default=Path("results/calibration_lock.json"))
    a=p.parse_args()
    result=run(a.train,a.validation,a.test,lock_path=a.lock)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,allow_nan=False)+"\n",encoding="utf-8")
    print("CONFIG",json.dumps(result["config"]))
    print("GATE",json.dumps(result["gate"]))
    for r in result["summary"]:
        if r["step"] in (0,5,10) and (r["phase"]=="analysis" or r["model"] in ("hybrid","enkf")):
            print("RESULT",json.dumps({k:r[k] for k in ("budget","step","phase","model","full_rmse","resolved_rmse",
                "full_coverage90","resolved_coverage90","full_nlpd","resolved_nlpd","full_width90","nis",
                "scalar_measurements","energy","enstrophy","truth_resolved_energy","truth_resolved_enstrophy","divergence_rms","seconds")}))
    for r in result["paired"]:
        if r["phase"]=="analysis" and r["metric"] in ("full_rmse","full_nlpd","resolved_nlpd","full_coverage90") and r["reference"] in ("enkf","enkf96","snapshot","open_loop","R_only"):
            print("PAIRED",json.dumps(r))


if __name__=="__main__":
    main()
