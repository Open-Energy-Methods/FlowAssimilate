import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plot_fno_external import plot as plot_external

def plot(r,out):
    out.mkdir(parents=True,exist_ok=True)
    plot_external(r,out)
    top=r["screen"][:12]
    labels=[f"{x['dt']:g}/{x['nu']:g}/{x['sign']:+g}/{x['force']:+g}" for x in top]
    fig,ax=plt.subplots(figsize=(10,5),layout="constrained")
    ax.barh(labels[::-1],[x["mean_rel"] for x in top[::-1]])
    ax.set(xlabel="Mean N32 relative resolved error",ylabel="dt / nu / sign / force",title="Training-only candidate ranking")
    fig.savefig(out/"candidate_ranking.png",dpi=180);plt.close(fig)
    rr=r["confirmation"]["records"]
    fig,ax=plt.subplots(figsize=(9,4),layout="constrained")
    ix=np.arange(len(rr))
    ax.plot(ix,[x["forecast_rel"] for x in rr],"o-",label="forward")
    ax.plot(ix,[x["persistence_rel"] for x in rr],"o--",label="persistence")
    ax.axhline(.05,color="black",ls=":",label="gate")
    ax.set(xlabel="Independent training confirmation interval",ylabel="Relative raw error");ax.legend()
    fig.savefig(out/"confirmation.png",dpi=180);plt.close(fig)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("input",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    plot(json.loads(a.input.read_text()),a.out)
