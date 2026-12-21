"""Common-mask comparison; known covariance is a reference, not estimated noise."""
import argparse
import json
from pathlib import Path
import numpy as np
from . import robustness as r
from .geometry_study import GEOMETRIES, BUDGETS, TEST as PREVIOUS_TEST
from .geometry import sensor_sites
from .fno_convention import hash_manifest

TEST=tuple(range(1060,1072))
NOISE=("gaussian","correlated")
ARMS=("diagonal","known_covariance")


def common_mask(n,case):
    """Exclude the union of all observed components at either budget."""
    sites=np.unique(np.concatenate([sensor_sites(n,max(BUDGETS),g,r.SEED+case)
                                     for g in GEOMETRIES]))
    obs=(2*sites[:,None]+np.arange(2)).ravel()
    mask=np.setdiff1d(np.arange(2*n*n),obs)
    if not len(mask): raise ValueError("empty common evaluation region")
    return mask


def aggregate(rows,ids):
    rng=np.random.default_rng(20261221)
    boot=rng.integers(0,len(ids),size=(10000,len(ids)))
    groups={}
    for a in rows:
        if a["step"]>=6:
            groups.setdefault((a["budget"],a["geometry"],a["noise"],a["phase"],a["model"],a["row"]),[]).append(a)
    out=[]
    for b in BUDGETS:
        for g in GEOMETRIES:
            for n in NOISE:
                for p in ("forecast","analysis"):
                    for metric in ("full_rmse","full_nlpd","full_coverage90","full_width90"):
                        def vector(m):
                            blocks=[groups[b,g,n,p,m,i] for i in ids]
                            if any(sorted(a["step"] for a in x)!=list(range(6,20)) for x in blocks):
                                raise ValueError("incomplete trajectory")
                            return np.array([np.mean([a[metric] for a in x]) for x in blocks])
                        a,c=map(vector,ARMS)
                        delta=c-a
                        out.append(dict(budget=b,geometry=g,noise=n,phase=p,metric=metric,
                                        diagonal=float(a.mean()),known_covariance=float(c.mean()),
                                        difference=float(delta.mean()),ci95=np.quantile(delta[boot].mean(1),[.025,.975]).tolist()))
    return out


def run(path,lock_path,output):
    if set(TEST)&set(r.TRAIN+r.VAL+r.TEST+PREVIOUS_TEST):
        raise ValueError("overlapping known splits")
    d,state,fit,cap,z=r.prepare(path)
    lock=json.loads(Path(lock_path).read_text());m=lock["manifest"]
    if hash_manifest(m)!=lock["sha256"] or m["source_sha256"]!=d.sha or m["train"]!=list(r.TRAIN) or m["validation"]!=list(r.VAL):
        raise ValueError("incompatible frozen model")
    candidate=m["selection"]["candidate"]
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    masks={i:common_mask(state.solver.n,i).tolist() for i in TEST}
    protocol=dict(ids=list(TEST),geometries=list(GEOMETRIES),budgets=list(BUDGETS),
                  noise=list(NOISE),arms=list(ARMS),masks=masks,source_sha256=d.sha,
                  lock_sha256=lock["sha256"],candidate=candidate,
                  scope="known noise covariance reference; not learned covariance; fresh relative to listed splits")
    (output/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
    x,f=r.fields(r.read(d,TEST),state);rows=[]
    for i,truth,full in zip(TEST,x,f):
        for b in BUDGETS:
            for g in GEOMETRIES:
                for n in NOISE:
                    setup=r.observation_setup(state,fit,full,i,b,g,n)
                    mask=np.array(masks[i])
                    if np.intersect1d(mask,setup["obs"]).size:
                        raise ValueError("evaluation mask leaks observed sites")
                    setup["unobs"]=mask
                    for arm in ARMS:
                        setup["assumed_rho"]=.5 if n=="correlated" and arm=="known_covariance" else 0.
                        rr=r.evaluate(state,fit,truth,full,i,b,z,"nominal",arm,candidate,setup)
                        rows.extend(dict(a,geometry=g,noise=n,mask_size=len(mask)) for a in rr)
        print("TEST_ROW",i,flush=True)
    (output/"records.json").write_text(json.dumps(rows,allow_nan=False)+"\n")
    (output/"paired.json").write_text(json.dumps(aggregate(rows,TEST),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("file",type=Path)
    p.add_argument("--lock",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    run(a.file,a.lock,a.output)
