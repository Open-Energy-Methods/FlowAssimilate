"""Training-only integration check; never accesses validation or test rows."""
import argparse,json,time
from pathlib import Path
import numpy as np
from flowassimilate.fno_canonical import Canonical
from flowassimilate.fno_external import TRAIN,fields
from flowassimilate.robustness import (FastState,PHYSICS,fit_prior,read,qualify_cap,
    observation_setup,evaluate,CANDIDATES,FRAMES,SEED)
from flowassimilate.hybrid import simplex

def run(path):
    tic=time.perf_counter()
    d=Canonical(path);state=FastState(PHYSICS)
    raw=read(d,TRAIN);fit,x=fit_prior(state,raw)
    cap=qualify_cap(state,x)
    assert cap["passed"]
    z=[simplex(state.ncoef,SEED+t) for t in range(FRAMES-1)]
    xx,ff=fields(raw[:2],state);checks=[]
    for case,x,f in zip(TRAIN[:2],xx,ff):
        setup=observation_setup(state,fit,f,case,24)
        for scenario in ("nominal","outage"):
            for name in ("frozen","enkf"):
                rr=evaluate(state,fit,x,f,case,24,z,scenario,name,CANDIDATES[0],setup)
                assert len(rr)==(39 if scenario=="nominal" else 34)
                assert all(np.isfinite(a["full_nlpd"]) and a["divergence_rms"]<1e-12 for a in rr)
                assert all(sum(a["full_pit"])==464 for a in rr)
                if scenario=="outage":
                    assert not any(a["phase"]=="analysis" and 12<=a["step"]<=16 for a in rr)
                    p=next(a for a in rr if a["phase"]=="forecast" and a["step"]==17)
                    q=next(a for a in rr if a["phase"]=="analysis" and a["step"]==17)
                    assert p["lead"]==6 and p["scalar_measurements"]==576 and q["scalar_measurements"]==624
                last=next(a for a in rr if a["phase"]=="analysis" and a["step"]==19)
                checks.append(dict(row=case,scenario=scenario,model=name,records=len(rr),
                    final_measurements=last["scalar_measurements"],max_divergence=max(a["divergence_rms"] for a in rr)))
    return dict(status="PASS",training_only=True,training_rows=list(TRAIN),diagnostic_rows=list(TRAIN[:2]),
                cap=cap,checks=checks,noise_std=fit["sigma"],elapsed_seconds=time.perf_counter()-tic,
                limitation="In-sample execution check; no predictive performance or calibration claim.")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("file",type=Path);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();r=run(a.file)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    print("PREFLIGHT",json.dumps(r))
