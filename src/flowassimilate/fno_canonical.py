"""Fixed original FNO low-viscosity archive check and gated assimilation.

Different checksum-pinned MATLAB mirror, not a further fitted repack hypothesis.
"""
import argparse,json,platform,time
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from .fno_external import (checksum,Dataset,TRAIN,VALIDATION,TEST,STEPS,ALPHA,GAMMA,
    SEED,fit_prior,trial,summarize)
from .fno_convention import ConfiguredState,confirm,hash_manifest
from .hybrid import simplex

REVISION="4ca64e37d8534c9ba51948d0728ad43786335dc1"
SHA256="b4995d0180ec15f06878e17527fd3e08a8f504bbc059ee025caffad11a9a82c0"
URL=f"https://huggingface.co/datasets/sogeeking/navier-stokes-1e-5/resolve/{REVISION}/NavierStokes_V1e-5_N1200_T20.mat"
CHECK=TRAIN[12:20]


class Canonical:
    def __init__(self,path,expected=SHA256):
        self.sha=checksum(path)
        if expected and self.sha!=expected:raise ValueError("canonical SHA256 mismatch")
        d=loadmat(path,variable_names=["u","t"],verify_compressed_data_integrity=True)
        self.u=d["u"];self.t=np.asarray(d["t"],float).squeeze()
        if self.u.shape!=(1200,64,64,20):raise ValueError(f"unexpected u shape {self.u.shape}")
        if self.t.shape!=(20,) or not np.isfinite(self.t).all() or np.min(np.diff(self.t))<=0:
            raise ValueError(f"invalid stored time coordinates {self.t}")
        if not np.allclose(np.diff(self.t),1.,rtol=1e-6,atol=1e-6):
            raise ValueError(f"expected original FNO unit interval, got {self.t}")

    def read(self,ids):
        a=np.moveaxis(np.asarray(self.u[list(ids),...,:STEPS],float),-1,1)
        if not np.isfinite(a).all():raise ValueError("nonfinite requested data")
        return a


def run(path,repack=None):
    start=time.perf_counter();d=Canonical(path)
    c=dict(dt=float(np.diff(d.t).mean()),nu=1e-5,sign=1.,force=.1)
    manifest=dict(train=list(TRAIN),check=list(CHECK),validation=list(VALIDATION),test=list(TEST),
                  config=c,alpha=ALPHA,gamma=GAMMA,source_revision=REVISION,source_sha256=d.sha)
    lock=dict(manifest=manifest,sha256=hash_manifest(manifest))
    print("CANONICAL_LOCK",json.dumps(lock),flush=True)
    prov=dict(url=URL,revision=REVISION,sha256=d.sha,license="MIT per mirror dataset card",
              bytes=Path(path).stat().st_size,shape=list(d.u.shape),dtype=str(d.u.dtype),time=d.t.tolist())
    result=dict(provenance=prov,lock=lock,status="blocked_canonical_physics")
    if repack is not None:
        # Comparison only on four already-used training IDs, never test.
        other=Dataset(repack)
        a=d.read(TRAIN[:4]);b=other.read(TRAIN[:4])
        result["repack_comparison"]=dict(ids=list(TRAIN[:4]),
            relative_l2=float(np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-15)),
            max_abs=float(np.max(abs(a-b))),exact_equal=bool(np.array_equal(a,b)))
        print("REPACK_COMPARISON",json.dumps(result["repack_comparison"]),flush=True)
    qual=confirm(d.read(CHECK),c,ids=CHECK)
    result["qualification"]=qual
    print("QUALIFICATION",json.dumps(qual),flush=True)
    if not qual["gate"]["passed"]:
        return result
    state=ConfiguredState(c);fit=fit_prior(state,d.read(TRAIN))
    z=[simplex(state.ncoef,SEED+t) for t in range(STEPS-1)]
    cfg=dict(physics_lock=lock,noise_std=fit["sigma"],training_velocity_rms=fit["scale"],
             model_n=16,reference_n=64,state_dimension=state.ncoef,quadrature_members=state.ncoef+1,
             budgets=[8,24],frames=STEPS,python=platform.python_version(),numpy=np.__version__)
    result["assimilation_lock"]=dict(manifest=cfg,sha256=hash_manifest(cfg))
    print("ASSIMILATION_LOCK",json.dumps(result["assimilation_lock"]),flush=True)
    for name,ids in (("validation",VALIDATION),("test",TEST)):
        data=d.read(ids)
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
    result["elapsed_seconds"]=time.perf_counter()-start
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("file",type=Path);p.add_argument("--repack",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();r=run(a.file,a.repack)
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
