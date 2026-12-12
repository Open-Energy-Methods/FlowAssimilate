"""Independent arithmetic and protocol audit of archived canonical FNO output.

No import from flowassimilate, no raw source fields, no regeneration of forecasts.
Checks lock integrity, qualification, all raw-record summaries, paired bootstrap
intervals, information budgets, initial-control equivalence and reported gate.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

MODELS=("hybrid","enkf","snapshot","open_loop","persistence")
BUDGETS=(8,24)
KEYS=("full_rmse","normalized_full_rmse","resolved_rmse","full_coverage90",
      "resolved_coverage90","full_nlpd","resolved_nlpd","full_width90","resolved_width90",
      "energy","enstrophy","truth_resolved_energy","truth_resolved_enstrophy","divergence_rms","seconds")


def check_lock(lock):
    h=hashlib.sha256(json.dumps(lock["manifest"],sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    assert h==lock["sha256"]
    return h


def audit(result):
    assert result["status"]=="held_out_complete"
    phys=result["lock"];assim=result["assimilation_lock"]
    psha=check_lock(phys);asha=check_lock(assim)
    m=phys["manifest"];a=assim["manifest"]
    assert a["physics_lock"]==phys
    assert result["provenance"]["sha256"]==m["source_sha256"]
    assert result["provenance"]["shape"]==[1200,64,64,20]
    np.testing.assert_array_equal(result["provenance"]["time"],np.arange(1,21))
    assert m["config"]==dict(dt=1.,nu=1e-5,sign=1.,force=.1)
    assert m["alpha"]==.025 and m["gamma"]==1
    assert m["train"]==list(range(32)) and m["check"]==list(range(12,20))
    assert m["validation"]==list(range(900,912)) and m["test"]==list(range(1000,1024))
    assert len(set(m["train"]+m["validation"]+m["test"]))==68
    assert a["budgets"]==list(BUDGETS) and a["frames"]==6
    assert a["state_dimension"]==120 and a["quadrature_members"]==121
    np.testing.assert_allclose(a["noise_std"],.15*a["training_velocity_rms"],atol=1e-14)
    q=result["qualification"];rr=q["records"];g=q["gate"]
    assert {(x["row"],x["step"]) for x in rr}=={(i,t) for i in m["check"] for t in range(3)} and len(rr)==24
    limits={"forecast":("forecast_rel",.05),"projection":("projection_fraction",.05),
            "mean":("mean_fraction",.01),"temporal":("temporal_rel",.005),"grid":("grid_rel",.02)}
    for k,(field,limit) in limits.items():
        val=max(x[field] for x in rr);assert val==g["max_"+k] and val<limit
    assert all(x["forecast_rel"]<x["persistence_rel"] and 0<x["fine_dt"]<x["coarse_dt"] for x in rr)
    assert g["passed"] and g["beats_persistence"] and g["distinct_time_steps"]
    split_report={}
    for split in ("validation","test"):
        ids=m[split];n=len(ids);s=result[split]
        records={}
        for x in s["records"]:
            key=(x["budget"],x["model"],x["step"],x["phase"],x["row"])
            assert key not in records
            records[key]=x
            t=x["step"];b=x["budget"];model=x["model"];phase=x["phase"]
            assert b in BUDGETS and model in MODELS and x["row"] in ids
            assert 0<=t<6 and phase in ("forecast","analysis")
            assert phase=="analysis" or (t>0 and model!="snapshot")
            count=2*b*(1 if model in ("snapshot","open_loop","persistence") else t+int(phase=="analysis"))
            assert x["scalar_measurements"]==count
            assert x["divergence_rms"]<1e-12
            assert all(np.isfinite(x[k]) for k in KEYS)
            for k in ("full_coverage90","resolved_coverage90"):assert 0<=x[k]<=1
            np.testing.assert_allclose(x["normalized_full_rmse"],x["full_rmse"]/a["training_velocity_rms"],atol=1e-12)
        expected={(b,model,t,phase,i) for b in BUDGETS for model in MODELS for t in range(6)
                  for phase in ("forecast","analysis") if phase=="analysis" or (t>0 and model!="snapshot") for i in ids}
        assert set(records)==expected
        idx=np.random.default_rng(20261317).integers(0,n,(2000,n))
        summaries={}
        for x in s["summary"]:
            key=(x["budget"],x["model"],x["step"],x["phase"])
            assert key not in summaries
            summaries[key]=x
            vals=[records[key+(i,)] for i in ids]
            for k in KEYS:
                v=np.array([r[k] for r in vals])
                np.testing.assert_allclose(x[k],v.mean(),rtol=0,atol=1e-12)
                if k!="seconds":
                    np.testing.assert_allclose(x[k+"_ci95"],np.quantile(v[idx].mean(1),[.025,.975]),rtol=0,atol=1e-12)
            ns=[r["nis"] for r in vals if r["nis"] is not None]
            if ns:np.testing.assert_allclose(x["nis"],np.mean(ns),atol=1e-12)
            else:assert x["nis"] is None
            assert x["scalar_measurements"]==vals[0]["scalar_measurements"]
        assert set(summaries)=={k[:-1] for k in expected}
        for b in BUDGETS:
            for i in ids:
                h=records[b,"hybrid",0,"analysis",i];snap=records[b,"snapshot",0,"analysis",i]
                for k in KEYS:
                    if k!="seconds":np.testing.assert_allclose(h[k],snap[k],rtol=0,atol=1e-12)
        contrasts={}
        for p in s["paired"]:
            b=p["budget"];ref=p["reference"];metric=p["metric"]
            key=(b,ref,metric)
            assert key not in contrasts
            contrasts[key]=p
            d=np.array([records[b,"hybrid",5,"analysis",i][metric]-records[b,ref,5,"analysis",i][metric] for i in ids])
            np.testing.assert_allclose(p["difference"],d.mean(),rtol=0,atol=1e-12)
            np.testing.assert_allclose(p["ci95"],np.quantile(d[idx].mean(1),[.025,.975]),rtol=0,atol=1e-12)
        assert set(contrasts)=={(b,ref,k) for b in BUDGETS for ref in MODELS[1:] for k in ("full_rmse","full_nlpd")}
        final=summaries[24,"hybrid",5,"analysis"]
        forecast=summaries[24,"hybrid",5,"forecast"]
        report=dict(records=len(records),summary_rows=len(summaries),paired=len(contrasts),
                    final_full_coverage=final["full_coverage90"],final_resolved_coverage=final["resolved_coverage90"],
                    final_forecast_full_coverage=forecast["full_coverage90"])
        split_report[split]=report
        if split=="test":
            gate=dict(coverage=all(.85<=final[k]<=.95 for k in ("full_coverage90","resolved_coverage90")),
                      improves_open_loop=contrasts[24,"open_loop","full_rmse"]["ci95"][1]<0,
                      improves_snapshot_nlpd=contrasts[24,"snapshot","full_nlpd"]["ci95"][1]<0)
            gate["passed"]=all(gate.values())
            assert gate==result["gate"]
    return dict(audit="PASS",physics_lock=psha,assimilation_lock=asha,qualification_records=len(rr),
                splits=split_report,gate=result["gate"],
                limitations="Arithmetic/protocol audit of archived records, not independent physics regeneration or external custody.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("input",type=Path);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    report=audit(json.loads(a.input.read_text()))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("AUDIT",json.dumps(report))
