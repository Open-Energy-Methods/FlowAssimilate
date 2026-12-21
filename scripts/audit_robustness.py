"""Independent G4c record/lock audit; no imports from the assimilation package.

This checks the reported arithmetic, not source data secrecy or independently
recomputed dynamics. Can audit the archived workflow artifact without raw data.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

SCENARIOS=("nominal","outage","known_noise","unknown_noise")
MODELS=("frozen","selected","enkf","snapshot","open_loop")
LEVELS=(50,80,90,95)
METRICS=("full_rmse","resolved_rmse","normalized_full_rmse","full_nlpd","resolved_nlpd",
         "full_width90","resolved_width90","energy","enstrophy","truth_resolved_energy",
         "truth_resolved_enstrophy","divergence_rms")+tuple(f"{k}_coverage{l}" for k in ("full","resolved") for l in LEVELS)


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-11)


def available(sc,t):
    return not (sc=="outage" and 12<=t<=16)


def expected(sc,model,budget):
    """Enumerate genuine phases and info counts independently of filter code."""
    updates=[t for t in range(20) if available(sc,t) and (model!="open_loop" or t<=5)]
    out={}
    if model=="snapshot":
        return {(t,"analysis"):(2*budget,0) for t in updates}
    for t in range(20):
        past=[i for i in updates if i<t]
        if t:
            out[t,"forecast"]=(2*budget*len(past),t-past[-1])
        if t in updates:
            out[t,"analysis"]=(2*budget*(len(past)+1),0)
    return out


def audit(result,lock):
    assert lock==result["lock"]
    m=lock["manifest"]
    digest=hashlib.sha256(json.dumps(m,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    assert digest==lock["sha256"]
    assert m["train"]==list(range(32))
    assert m["validation"]==list(range(912,924))
    assert m["test"]==list(range(1024,1048))
    assert len(set(m["train"]+m["validation"]+m["test"]))==68
    assert m["frames"]==20
    assert m["physics"]==dict(dt=1.,nu=1e-5,sign=1.,force=.1)
    assert m["cap"]["passed"] and m["cap"]["max_relative"]<1e-4
    close(m["noise_std"],.15*m["training_scale"])
    val=result["validation_records"];table=m["validation_table"]
    vv={}
    for r in val:
        i=int(r["model"]);sc=r["scenario"];t=r["step"];p=r["phase"];row=r["row"]
        k=(i,sc,t,p,row)
        assert k not in vv
        vv[k]=r
        assert sc in ("nominal","outage") and r["budget"]==24
        assert row in m["validation"] and 0<=i<len(m["candidates"])
        assert expected(sc,"frozen",24)[t,p]==(r["scalar_measurements"],r["lead"])
    assert len(vv)==len(m["validation"])*len(m["candidates"])*(39+34)
    for i,c in enumerate(m["candidates"]):
        a=table[i]
        assert a["index"]==i and a["candidate"]==c
        ns=[];cov=[]
        for sc in ("nominal","outage"):
            for p in ("forecast","analysis"):
                rr=[r for k,r in vv.items() if k[0]==i and k[1]==sc and k[2]>=6 and k[3]==p]
                g=a["groups"][sc+"_"+p]
                for n,k in (("full","full_coverage90"),("resolved","resolved_coverage90"),("nlpd","full_nlpd")):
                    v=float(np.mean([r[k] for r in rr]));close(v,g[n])
                    if n=="nlpd":ns.append(v)
                    else:cov.append(v)
        close(a["mean_nlpd"],np.mean(ns))
        assert a["eligible"]==all(.85<=v<=.95 for v in cov)
    eligible=[a for a in table if a["eligible"]]
    winner=min(eligible or table,key=lambda a:(a["mean_nlpd"],a["index"]))
    assert winner==m["selection"] and bool(eligible)==m["validation_guardrail"]
    # Rebuild all test record keys and check observation counts, lead, PIT counts.
    ids=m["test"];n=len(ids);records={}
    for r in result["records"]:
        key=(r["budget"],r["scenario"],r["model"],r["step"],r["phase"],r["row"])
        assert key not in records
        records[key]=r
        b,sc,model,t,p,i=key
        assert b in (8,24) and sc in SCENARIOS and model in MODELS and i in ids
        assert expected(sc,model,b)[t,p]==(r["scalar_measurements"],r["lead"])
        assert (r["nis"] is not None)==(p=="analysis")
        assert r["divergence_rms"]<1e-12
        close(r["normalized_full_rmse"],r["full_rmse"]/m["training_scale"])
        for k in ("full","resolved"):
            c=[r[f"{k}_coverage{l}"] for l in LEVELS]
            assert 0<=c[0]<=c[1]<=c[2]<=c[3]<=1
            hist=r[f"{k}_pit"]
            assert len(hist)==10 and sum(hist)==512-2*b
            assert all(v>=0 for v in hist)
        assert all(np.isfinite(r[k]) for k in METRICS)
    keys={(b,sc,model,t,p,i) for b in (8,24) for sc in SCENARIOS for model in MODELS
          for t,p in expected(sc,model,b) for i in ids}
    assert set(records)==keys
    grouped={}
    for k,r in records.items():grouped.setdefault(k[:-1],[]).append(r)
    idx=np.random.default_rng(m["seed"]+100).integers(0,n,(2000,n))
    summaries={}
    for a in result["summary"]:
        k=(a["budget"],a["scenario"],a["model"],a["step"],a["phase"])
        assert k not in summaries
        summaries[k]=a
        rr=sorted(grouped[k],key=lambda r:r["row"])
        for metric in METRICS+("full_z2","resolved_z2","seconds"):
            v=np.array([r[metric] for r in rr]);close(a[metric],v.mean())
            if metric!="seconds":close(a[metric+"_ci95"],np.quantile(v[idx].mean(1),[.025,.975]))
        for metric in ("full_pit","resolved_pit"):
            hist=np.sum([r[metric] for r in rr],axis=0);close(a[metric],hist/hist.sum())
        assert (a["scalar_measurements"],a["lead"])==expected(k[1],k[2],k[0])[k[3],k[4]]
        if a["phase"]=="analysis":close(a["nis"],np.mean([r["nis"] for r in rr]))
        else:assert a["nis"] is None
    assert set(summaries)==set(grouped)
    idx=np.random.default_rng(m["seed"]+101).integers(0,n,(2000,n))
    def steps(b,sc,model,p):
        return {t for t,q in expected(sc,model,b) if t>=6 and p==q}
    def vector(b,sc,model,p,k,ts):
        return np.array([np.mean([records[b,sc,model,t,p,i][k] for t in sorted(ts)]) for i in ids])
    agg={}
    for a in result["aggregate"]:
        k=(a["budget"],a["scenario"],a["model"],a["phase"]);assert k not in agg
        agg[k]=a;ts=steps(*k)
        assert ts
        for metric in METRICS:
            v=vector(*k,metric,ts);close(a[metric],v.mean())
            close(a[metric+"_ci95"],np.quantile(v[idx].mean(1),[.025,.975]))
    assert set(agg)=={(b,sc,model,p) for b in (8,24) for sc in SCENARIOS for model in MODELS
                      for p in ("forecast","analysis") if steps(b,sc,model,p)}
    paired={}
    for a in result["paired"]:
        b,sc,p,ref,metric=(a[k] for k in ("budget","scenario","phase","reference","metric"))
        k=(b,sc,p,ref,metric);assert k not in paired
        paired[k]=a;ts=steps(b,sc,"selected",p)&steps(b,sc,ref,p)
        assert a["steps"]==sorted(ts) and ts
        d=vector(b,sc,"selected",p,metric,ts)-vector(b,sc,ref,p,metric,ts)
        close(a["difference"],d.mean());close(a["ci95"],np.quantile(d[idx].mean(1),[.025,.975]))
    assert set(paired)=={(b,sc,p,ref,k) for b in (8,24) for sc in SCENARIOS
                        for p in ("forecast","analysis") for ref in MODELS if ref!="selected"
                        for k in ("full_rmse","full_nlpd","resolved_nlpd")
                        if steps(b,sc,"selected",p)&steps(b,sc,ref,p)}
    cov=all(.85<=agg[24,sc,"selected",p][k]<=.95 for sc in ("nominal","outage")
            for p in ("forecast","analysis") for k in ("full_coverage90","resolved_coverage90"))
    a=paired[24,"nominal","forecast","frozen","full_nlpd"]
    gate=dict(validation_guardrail=bool(eligible),test_late_coverage=cov,
              nominal_forecast_nlpd_improves=a["difference"]<0,nominal_forecast_nlpd_ci_below_zero=a["ci95"][1]<0)
    gate["passed"]=gate["validation_guardrail"] and cov and gate["nominal_forecast_nlpd_improves"]
    assert gate==result["gate"]
    return dict(audit="PASS",lock_sha256=digest,validation_records=len(val),test_records=len(records),
                summaries=len(summaries),aggregate_rows=len(agg),paired=len(paired),selection=winner["candidate"],gate=gate,
                limitations="Independent arithmetic, split and bookkeeping audit only; not independent physics or external custody.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("result",type=Path);p.add_argument("lock",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();r=audit(json.loads(a.result.read_text()),json.loads(a.lock.read_text()))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    print("AUDIT",json.dumps(r))
