"""End-to-end calibration study, with independent synthetic replicate errors.
No test truth used to estimate covariance. Gaussian assimilation in every arm.
"""
import argparse,json
from pathlib import Path
import numpy as np
from . import robustness as r
from .covariance_study import common_mask,TEST as COV_TEST
from .geometry_study import TEST as GEO_TEST
from .noise_calibration import calibration_differences,estimate_covariance
from .fno_convention import hash_manifest

TEST=tuple(range(1072,1084))
GEOMETRIES=("uniform","blind_region")
BUDGETS=(8,24)
SIZES=(12,96)
FAMILIES=("independent","correlated","student_t","contaminated")
ARMS=("original","oracle_covariance","estimated_diagonal","estimated_structured","estimated_robust")


def errors(rng,n,p,family):
    x=rng.normal(size=(n,p))
    if family=="independent":return x
    if family=="correlated":return np.sqrt(.5)*(x+rng.normal(size=(n,1)))
    if family=="student_t":return rng.standard_t(4,size=(n,p))/np.sqrt(2)
    if family=="contaminated":
        return x*np.where(rng.random((n,1))<.05,5.,1.)/np.sqrt(2.2)
    raise ValueError(family)


def oracle(p,family,sigma):
    return sigma**2*(.5*(np.eye(p)+np.ones((p,p))) if family=="correlated" else np.eye(p))


def calibration(case,b,family,sigma):
    rng=np.random.default_rng(np.random.SeedSequence([20261221,case,b,FAMILIES.index(family),1]))
    signal=rng.normal(size=(max(SIZES),2*b))*10*sigma
    a=signal+sigma*errors(rng,max(SIZES),2*b,family)
    c=signal+sigma*errors(rng,max(SIZES),2*b,family)
    return calibration_differences(a,c)


def summarize(rows,ids):
    groups={}
    for a in rows:
        if a["step"]>=6:
            groups.setdefault((a["budget"],a["geometry"],a["noise"],a["calibration_size"],a["phase"],a["model"],a["row"]),[]).append(a)
    boot=np.random.default_rng(42).integers(0,len(ids),(10000,len(ids)))
    out=[]
    for b in BUDGETS:
        for g in GEOMETRIES:
            for n in FAMILIES:
                for size in SIZES:
                    for phase in ("analysis","forecast"):
                        for metric in ("full_rmse","full_nlpd","full_coverage90","full_width90"):
                            def vector(arm):
                                blocks=[groups[b,g,n,size,phase,arm,i] for i in ids]
                                if any(sorted(a["step"] for a in v)!=list(range(6,20)) for v in blocks):
                                    raise ValueError("incomplete trajectory")
                                return np.array([np.mean([a[metric] for a in v]) for v in blocks])
                            baseline=vector("original")
                            for arm in ARMS:
                                v=vector(arm);delta=v-baseline
                                out.append(dict(budget=b,geometry=g,noise=n,calibration_size=size,phase=phase,metric=metric,
                                    arm=arm,mean=float(v.mean()),difference=float(delta.mean()),ci95=np.quantile(delta[boot].mean(1),[.025,.975]).tolist()))
    return out


def run(path,lock_path,output):
    if set(TEST)&set(r.TRAIN+r.VAL+r.TEST+COV_TEST+GEO_TEST):raise ValueError("split overlap")
    d,state,fit,cap,z=r.prepare(path)
    lock=json.loads(Path(lock_path).read_text());m=lock["manifest"]
    if hash_manifest(m)!=lock["sha256"] or m["source_sha256"]!=d.sha or m["train"]!=list(r.TRAIN) or m["validation"]!=list(r.VAL):
        raise ValueError("incompatible frozen model")
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    protocol=dict(ids=list(TEST),geometries=GEOMETRIES,budgets=BUDGETS,families=FAMILIES,
        sizes=SIZES,arms=ARMS,source_sha256=d.sha,lock_sha256=lock["sha256"],candidate=m["selection"]["candidate"],
        calibration="independent synthetic replicate pairs; two scalar observations per channel per pair",
        scope="Gaussian likelihood in all arms; oracle second moment not true heavy-tailed likelihood; fresh relative to listed splits")
    (output/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
    x,f=r.fields(r.read(d,TEST),state);rows=[];matrices=[]
    for i,truth,full in zip(TEST,x,f):
        mask=common_mask(state.solver.n,i)
        for b in BUDGETS:
            for family in FAMILIES:
                sigma=fit["sigma"];target=oracle(2*b,family,sigma)
                cal=calibration(i,b,family,sigma)
                rng=np.random.default_rng(np.random.SeedSequence([20261221,i,b,FAMILIES.index(family),2]))
                eps=errors(rng,r.FRAMES,2*b,family)
                for size in SIZES:
                    covs={"original":sigma**2*np.eye(2*b),"oracle_covariance":target}
                    for method in ("diagonal","structured","robust"):
                        covs["estimated_"+method]=estimate_covariance(cal[:size],method)
                    for arm,C in covs.items():
                        matrices.append(dict(row=i,budget=b,noise=family,calibration_size=size,arm=arm,
                            covariance=C.tolist(),relative_error=float(np.linalg.norm(C-target)/np.linalg.norm(target)),
                            calibration_scalar_count=0 if arm in ("original","oracle_covariance") else 4*b*size))
                    for g in GEOMETRIES:
                        setup=r.observation_setup(state,fit,full,i,b,g)
                        if np.intersect1d(mask,setup["obs"]).size:raise ValueError("mask leakage")
                        setup["unobs"]=mask;setup["eps"]=eps
                        for arm,C in covs.items():
                            setup["calibrated_noise_cov"]=C
                            rr=r.evaluate(state,fit,truth,full,i,b,z,"nominal",arm,m["selection"]["candidate"],setup)
                            rows.extend(dict(a,geometry=g,noise=family,calibration_size=size) for a in rr)
        print("TEST_ROW",i,flush=True)
    (output/"records.json").write_text(json.dumps(rows,allow_nan=False)+"\n")
    (output/"calibration.json").write_text(json.dumps(matrices,allow_nan=False)+"\n")
    (output/"paired.json").write_text(json.dumps(summarize(rows,TEST),allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("file",type=Path);p.add_argument("--lock",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args();run(a.file,a.lock,a.output)
