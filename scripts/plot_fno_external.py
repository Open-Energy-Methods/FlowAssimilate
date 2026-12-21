import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def plot(r,out):
    out.mkdir(parents=True,exist_ok=True)
    q=r["qualification"]["records"]
    fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
    for k in ("forecast_rel","persistence_rel","projection_fraction","temporal_rel","grid_rel"):
        ax.plot([x["row"] for x in q],[max(x[k],1e-14) for x in q],"o-",label=k)
    ax.set(yscale="log",xlabel="Training row",ylabel="Relative vorticity error");ax.legend(fontsize=8)
    fig.savefig(out/"physics_gate.png",dpi=180);plt.close(fig)
    if "test" not in r:return
    rows=r["test"]["summary"]
    for b in (8,24):
        fig,ax=plt.subplots(2,2,figsize=(10,7),layout="constrained")
        for a,k in zip(ax.flat,("normalized_full_rmse","full_coverage90","resolved_coverage90","full_nlpd")):
            for m in ("hybrid","enkf","snapshot","open_loop","persistence"):
                rr=[x for x in rows if x["budget"]==b and x["model"]==m and x["phase"]=="analysis"]
                a.plot([x["step"] for x in rr],[x[k] for x in rr],label=m)
            if "coverage" in k:a.axhline(.9,ls=":",color="black")
            a.set(xlabel="Stored interval",ylabel=k);a.legend(fontsize=8)
        fig.savefig(out/f"heldout_{b}.png",dpi=180);plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("input",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    plot(json.loads(a.input.read_text()),a.out)
