"""Restartable G4c orchestration: validation lock -> disjoint test shards -> total."""
import argparse,json,os,time
from pathlib import Path
import numpy as np
from . import robustness as r
from .fno_convention import hash_manifest

N_SHARDS=8

def ids_for(shard):
    if not isinstance(shard,int) or not 0<=shard<N_SHARDS:
        raise ValueError("invalid shard index")
    return r.TEST[3*shard:3*(shard+1)]

def verify_lock(lock):
    m=lock["manifest"]
    if hash_manifest(m)!=lock["sha256"]:
        raise ValueError("lock digest mismatch")
    expected=dict(train=list(r.TRAIN),validation=list(r.VAL),test=list(r.TEST),
        frames=r.FRAMES,scenarios=list(r.SCENARIOS),candidates=[list(c) for c in r.CANDIDATES],
        source_sha256=r.SHA256,source_revision=r.REVISION,physics=r.PHYSICS,seed=r.SEED)
    for k,v in expected.items():
        if m[k]!=v:
            raise ValueError("unexpected lock field: "+k)
    winner,eligible=r.select(m["validation_table"])
    if winner!=m["selection"] or eligible!=m["validation_guardrail"]:
        raise ValueError("inconsistent validation selection")
    if winner["candidate"]!=list(r.CANDIDATES[winner["index"]]):
        raise ValueError("inconsistent candidate index")
    if not m["cap"]["passed"] or m["cap"]["max_relative"]>=1e-4:
        raise ValueError("integration qualification missing")
    return m

def replay_check(lock,original):
    """No new model choice from an interrupted experiment: fixed validation replay."""
    m=verify_lock(lock);p=verify_lock(original)
    if m["selection"]["index"]!=p["selection"]["index"] or m["validation_guardrail"]!=p["validation_guardrail"]:
        raise ValueError("validation replay changed locked selection")
    for a,b in zip(m["validation_table"],p["validation_table"]):
        if (a["index"],a["candidate"],a["eligible"])!=(b["index"],b["candidate"],b["eligible"]):
            raise ValueError("validation replay changed candidate classification")
        for group in a["groups"]:
            for key in ("full","resolved","nlpd"):
                np.testing.assert_allclose(a["groups"][group][key],b["groups"][group][key],
                    rtol=0,atol=1e-6)
        np.testing.assert_allclose(a["mean_nlpd"],b["mean_nlpd"],rtol=0,atol=1e-6)

def read_json(path):
    return json.loads(Path(path).read_text())

def write_json(path,x):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(x,allow_nan=False)+"\n")
    tmp.replace(path)

def run_validation(data,original,folder,commit):
    start=time.perf_counter()
    d,state,fit,cap,z=r.prepare(data)
    lock,val=r.validate(d,state,fit,cap,z)
    replay_check(lock,read_json(original))
    folder=Path(folder)
    write_json(folder/"robustness_lock.json",lock)
    write_json(folder/"validation.json",dict(lock_sha256=lock["sha256"],
        original_lock_sha256=read_json(original)["sha256"],commit=commit,
        records=val,elapsed_seconds=time.perf_counter()-start))
    print("LOCK",json.dumps(lock),flush=True)

def run_shard(data,lock_path,shard,output,commit):
    start=time.perf_counter()
    lock=read_json(lock_path);m=verify_lock(lock)
    d,state,fit,cap,z=r.prepare(data)
    if d.sha!=m["source_sha256"]:
        raise ValueError("source mismatch")
    for key,value in (("noise_std",fit["sigma"]),("training_scale",fit["scale"])):
        np.testing.assert_allclose(m[key],value,rtol=0,atol=1e-12)
    ids=ids_for(shard)
    records=r.evaluate_test(d,state,fit,z,lock,ids)
    write_json(output,dict(shard=shard,ids=list(ids),lock_sha256=lock["sha256"],
        commit=commit,records=records,elapsed_seconds=time.perf_counter()-start))
    print("SHARD_COMPLETE",shard,len(records),flush=True)

def merge_shards(shards,digest,commit):
    by_index={}
    for s in shards:
        i=s["shard"]
        ids=ids_for(i)
        if i in by_index or s["ids"]!=list(ids):
            raise ValueError("duplicate or misassigned shard")
        if s["lock_sha256"]!=digest or s["commit"]!=commit:
            raise ValueError("shard provenance mismatch")
        if {row["row"] for row in s["records"]}!=set(ids):
            raise ValueError("incomplete or foreign trajectory rows")
        by_index[i]=s
    if set(by_index)!=set(range(N_SHARDS)):
        raise ValueError("missing shards")
    return [row for i in range(N_SHARDS) for row in by_index[i]["records"]]

def assemble(validation_dir,shard_dir,output,commit):
    start=time.perf_counter()
    folder=Path(validation_dir)
    lock=read_json(folder/"robustness_lock.json");verify_lock(lock)
    val=read_json(folder/"validation.json")
    if val["commit"]!=commit or val["lock_sha256"]!=lock["sha256"]:
        raise ValueError("validation provenance mismatch")
    shards=[read_json(p) for p in Path(shard_dir).glob("shard-*.json")]
    records=merge_shards(shards,lock["sha256"],commit)
    elapsed=val["elapsed_seconds"]+sum(s["elapsed_seconds"] for s in shards)
    result=r.finalize(lock,val["records"],records,elapsed)
    result["config"]["elapsed_seconds"]+=time.perf_counter()-start
    result["config"].update(elapsed_definition="sum of validation, shard and assembly compute seconds, not wall time",
        execution="eight deterministic disjoint trajectory shards",
        commit=commit,original_lock_sha256=val["original_lock_sha256"],
        shard_seconds={str(s["shard"]):s["elapsed_seconds"] for s in shards})
    write_json(output,result)
    r.report(result)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--commit",default=os.environ.get("GITHUB_SHA","local"))
    sub=p.add_subparsers(dest="stage",required=True)
    a=sub.add_parser("validate");a.add_argument("data");a.add_argument("--original",required=True);a.add_argument("--folder",required=True)
    a=sub.add_parser("test");a.add_argument("data");a.add_argument("--lock",required=True);a.add_argument("--shard",type=int,required=True);a.add_argument("--output",required=True)
    a=sub.add_parser("assemble");a.add_argument("--validation-dir",required=True);a.add_argument("--shard-dir",required=True);a.add_argument("--output",required=True)
    a=p.parse_args()
    if a.stage=="validate":run_validation(a.data,a.original,a.folder,a.commit)
    elif a.stage=="test":run_shard(a.data,a.lock,a.shard,a.output,a.commit)
    else:assemble(a.validation_dir,a.shard_dir,a.output,a.commit)

if __name__=="__main__":
    main()
