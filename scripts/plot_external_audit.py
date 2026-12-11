import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def plot(r,out):
    out.mkdir(parents=True,exist_ok=True)
    rr=r["records"]
    if not rr:return
    keys=["normalized_spectral_divergence","finite_difference_divergence_rms",
          "longitudinal_energy_fraction","beyond_two_thirds_energy_fraction"]
    fig,ax=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    for a,k in zip(ax.flat,keys):
        a.boxplot([[max(x[k],1e-18) for x in rr if x["convention"]==c] for c in ("xy_uv","yx_uv")],
                  labels=["xy, uv","yx, uv"])
        a.set_yscale("log");a.set_ylabel(k.replace("_"," "))
    fig.suptitle("External training file: axis hypotheses, raw velocity")
    fig.savefig(out/"axis_diagnostics.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for a,k in zip(ax,("energy","enstrophy")):
        for c,ls in (("xy_uv","-"),("yx_uv","--")):
            for j,tr in enumerate(r["sampled_trajectories"]):
                rows=[x for x in rr if x["trajectory"]==tr and x["convention"]==c]
                a.plot([x["time"] for x in rows],[x[k] for x in rows],ls,alpha=.6,label=c if j==0 else None)
        a.set(xlabel="Stored time coordinate",ylabel=k);a.legend()
    fig.savefig(out/"energy_enstrophy.png",dpi=180);plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("input",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    plot(json.loads(a.input.read_text()),a.output)
