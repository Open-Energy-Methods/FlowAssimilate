"""Paired heavy-tailed observation study. No held-out tuning."""
import argparse,json
from pathlib import Path
import numpy as np
from . import robustness as r
from .covariance_study import common_mask,TEST as CT
from .geometry_study import TEST as GT
from .calibration_campaign import TEST as CAL, calibration,errors
from .noise_calibration import estimate_covariance
from .fno_convention import hash_manifest

TEST=tuple(range(1084,1096))
GEOMETRIES=("uniform","blind_region")
BUDGETS=(8,24)
FAMILIES=("independent","student_t","contaminated")
ARMS=("gaussian","calibrated_gaussian","student","calibrated_student")
SIZE=96
NU=4.

def summarize(rows):
    groups={}
    for a in rows:
        if a["step"]>=6:
            groups.setdefault((a["budget"],a["geometry"],a["noise"],a["phase"],a["model"],a["row"]),[]).append(a)
    boot=np.random.default_rng(42).integers(0,len(TEST),(10000,len(TEST)))
    out=[]
    for b in BUDGETS:
        for g in GEOMETRIES:
            for n in FAMILIES:
                for phase in ("analysis","forecast"):
                    for metric in ("full_rmse","full_nlpd","full_coverage90","full_width90","seconds"):
                        def vector(arm):
                            blocks=[groups[b,g,n,phase,arm,i] for i in TEST]
                            if any(sorted(a["step"] for a in v)!=list(range(6,20)) for v in blocks):
                                raise ValueError("incomplete trajectory")
                            return np.array([np.mean([a[metric] for a in v]) for v in blocks])
                        for arm,base in (("student","gaussian"),("calibrated_student","calibrated_gaussian"),
                                         ("calibrated_gaussian","gaussian"),("calibrated_student","gaussian")):
                            v,w=vector(arm),vector(base)
                            delta=v-w
                            out.append(dict(budget=b,geometry=g,noise=n,phase=phase,metric=metric,
                                arm=arm,reference=base,mean=float(v.mean()),baseline=float(w.mean()),
                                difference=float(delta.mean()),ci95=np.quantile(delta[boot].mean(1),[.025,.975]).tolist()))
    return out

def run(path,lock_path,output):
    if set(TEST)&set(r.TRAIN+r.VAL+r.TEST+CT+GT+CAL):
        raise ValueError("split overlap")
    d,state,fit,cap,z=r.prepare(path)
    lock=json.loads(Path(lock_path).read_text());m=lock["manifest"]
    if hash_manifest(m)!=lock["sha256"] or m["source_sha256"]!=d.sha or m["train"]!=list(r.TRAIN) or m["validation"]!=list(r.VAL):
        raise ValueError("invalid frozen model")
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    protocol=dict(ids=list(TEST),geometries=GEOMETRIES,budgets=BUDGETS,families=FAMILIES,
        arms=ARMS,nu=NU,calibration_pairs=SIZE,source_sha256=d.sha,lock_sha256=lock["sha256"],
        candidate=m["selection"]["candidate"],scope="independent channel Student-t, Gaussian state moment approximation; contaminated errors have shared frame scales; synthetic calibration")
    (output/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
    x,f=r.fields(r.read(d,TEST),state);rows=[];calibration_records=[]
    for i,truth,full in zip(TEST,x,f):
        mask=common_mask(state.solver.n,i)
        for b in BUDGETS:
            for family in FAMILIES:
                sigma=fit["sigma"]
                cal=calibration(i,b,family,sigma)
                C=estimate_covariance(cal[:SIZE],"diagonal")
                rng=np.random.default_rng(np.random.SeedSequence([20261221,i,b,FAMILIES.index(family),903]))
                eps=errors(rng,r.FRAMES,2*b,family)
                calibration_records.append(dict(row=i,budget=b,noise=family,covariance=C.tolist(),scalar_count=4*b*SIZE))
                for g in GEOMETRIES:
                    setup=r.observation_setup(state,fit,full,i,b,g)
                    if np.intersect1d(mask,setup["obs"]).size:raise ValueError("mask leakage")
                    setup["unobs"]=mask;setup["eps"]=eps
                    for arm in ARMS:
                        setup["calibrated_noise_cov"]=C if arm.startswith("calibrated") else sigma**2*np.eye(2*b)
                        setup["student_nu"]=NU if arm.endswith("student") else None
                        rr=r.evaluate(state,fit,truth,full,i,b,z,"nominal",arm,m["selection"]["candidate"],setup)
                        rows.extend(dict(a,geometry=g,noise=family) for a in rr)
        print("TEST_ROW",i,flush=True)
    (output/"records.json").write_text(json.dumps(rows,allow_nan=False)+"\n")
    (output/"calibration.json").write_text(json.dumps(calibration_records,allow_nan=False)+"\n")
    (output/"paired.json").write_text(json.dumps(summarize(rows),allow_nan=False)+"\n")
    diagnostics=[a["student_diagnostics"] for a in rows if "student_diagnostics" in a]
    report=dict(updates=len(diagnostics),nonconverged=sum(not a["converged"] for a in diagnostics),
                max_iterations=max(a["iterations"] for a in diagnostics),
                max_fixed_point_error=max(a["fixed_point_error"] for a in diagnostics))
    (output/"diagnostics.json").write_text(json.dumps(report,indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("file",type=Path);p.add_argument("--lock",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args();run(a.file,a.lock,a.output)
