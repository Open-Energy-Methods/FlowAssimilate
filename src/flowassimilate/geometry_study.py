"""Prospective geometry stress study using the existing G4c solver."""
import argparse
import json
from pathlib import Path
import numpy as np
from . import robustness as r
from .fno_convention import hash_manifest

GEOMETRIES=("random","uniform","clustered","blind_region")
NOISE=("gaussian","student_t","correlated")
BUDGETS=(8,24)
# Disjoint from G4c and its earlier explicitly excluded test IDs.
TEST=tuple(range(1048,1060))


def run(path,lock_path,output):
    if set(TEST)&set(r.TRAIN+r.VAL+r.TEST):
        raise RuntimeError("overlapping split")
    d,state,fit,cap,z=r.prepare(path)
    lock=json.loads(Path(lock_path).read_text())
    manifest=lock["manifest"]
    if hash_manifest(manifest)!=lock["sha256"]:
        raise ValueError("invalid validation lock")
    if manifest["source_sha256"]!=d.sha or manifest["train"]!=list(r.TRAIN) or manifest["validation"]!=list(r.VAL):
        raise ValueError("incompatible validation lock")
    candidate=manifest["selection"]["candidate"]
    protocol=dict(test=list(TEST),geometry=list(GEOMETRIES),noise=list(NOISE),
                  budgets=list(BUDGETS),candidate=candidate,lock_sha256=lock["sha256"],
                  source_sha256=d.sha,scenario="nominal",models=["selected","frozen","enkf"])
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    (output/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
    x,f=r.fields(r.read(d,TEST),state)
    rows=[]
    for case,truth,full in zip(TEST,x,f):
        for b in BUDGETS:
            for g in GEOMETRIES:
                for n in NOISE:
                    setup=r.observation_setup(state,fit,full,case,b,g,n)
                    for model,c in (("selected",candidate),("frozen",r.CANDIDATES[0]),("enkf",r.CANDIDATES[0])):
                        records=r.evaluate(state,fit,truth,full,case,b,z,"nominal",model,c,setup)
                        rows.extend(dict(a,geometry=g,noise=n) for a in records)
        print("TEST_ROW",case,flush=True)
    summaries=[]
    for b in BUDGETS:
        for g in GEOMETRIES:
            for n in NOISE:
                block=[a for a in rows if (a["budget"],a["geometry"],a["noise"])==(b,g,n)]
                summaries.extend(dict(a,geometry=g,noise=n) for a in r.summarize(block,TEST))
    (output/"records.json").write_text(json.dumps(rows,allow_nan=False)+"\n")
    (output/"summary.json").write_text(json.dumps(summaries,allow_nan=False)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("file",type=Path)
    p.add_argument("--lock",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    run(a.file,a.lock,a.output)


if __name__=="__main__":
    main()
