"""Integrity checks for the compact G4c log transcription, not raw-data audit."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHASES = {"forecast": ("frozen","selected","enkf","open_loop"),
          "analysis": ("frozen","selected","enkf","snapshot")}
SCENARIOS = ("nominal","outage","known_noise","unknown_noise")


def check(data):
    expected = {(b,s,p,m) for b in (8,24) for s in SCENARIOS
                for p,models in PHASES.items() for m in models}
    aggregates = {}
    for r in data["aggregates"]:
        key=(r["budget"],r["scenario"],r["phase"],r["model"])
        if key in aggregates or key not in expected:
            raise ValueError("unexpected or duplicate aggregate")
        if not all(math.isfinite(r[k]) for k in ("full_rmse","full_nlpd",
                    "full_coverage90","resolved_coverage90","full_width90")):
            raise ValueError("nonfinite metric")
        if not (0<=r["full_coverage90"]<=1 and 0<=r["resolved_coverage90"]<=1
                and r["full_rmse"]>=0 and r["full_width90"]>=0):
            raise ValueError("invalid metric")
        aggregates[key]=r
    if set(aggregates)!=expected:
        raise ValueError("missing aggregate")
    pairs=set()
    expected_pairs={(b,s,p,m,k) for b,s,p,m in expected if m!="selected"
                    for k in ("full_rmse","full_nlpd")}
    for r in data["logged_pairs"]:
        b,s,p,m,k=(r[x] for x in ("budget","scenario","phase","reference","metric"))
        key=(b,s,p,m,k)
        if key in pairs or key not in expected_pairs:
            raise ValueError("unexpected or duplicate paired summary")
        pairs.add(key)
        lo,hi=r["ci95"]
        if not all(map(math.isfinite,[lo,hi,r["difference"]])) or lo>hi:
            raise ValueError("invalid interval")
        expected_steps=list(range(6,20))
        if p=="analysis" and s=="outage":
            expected_steps=[i for i in expected_steps if not 12<=i<=16]
        if r["steps"]!=expected_steps:
            raise ValueError("incorrect scoring times")
        delta=aggregates[b,s,p,"selected"][k]-aggregates[b,s,p,m][k]
        if not math.isclose(delta,r["difference"],rel_tol=1e-8,abs_tol=1e-10):
            raise ValueError("paired point estimate differs from aggregate subtraction")
    if pairs!=expected_pairs:
        raise ValueError("missing paired summary")
    if data["audit"]["gate"]!=data["gate"] or data["audit"]["aggregate_rows"]!=len(aggregates):
        raise ValueError("inconsistent audit transcription")
    return {"aggregates":len(aggregates),"logged_pairs":len(pairs),
            "reported_scientific_gate":data["gate"]["passed"]}


if __name__=="__main__":
    print(json.dumps(check(json.loads((ROOT/"results/g4c_log_summary.json").read_text()))))
