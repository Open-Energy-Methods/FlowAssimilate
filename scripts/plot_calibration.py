"""Validation selection, fresh-test predictive diagnostics and physical fields."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(result,out):
    out.mkdir(parents=True,exist_ok=True)
    val=result["validation"];winner=result["lock"]["manifest"]["selection"]["name"]
    rows=result["summary"];b=max(result["config"]["budgets"])
    def sel(budget,name,phase="analysis"):
        return [r for r in rows if r["budget"]==budget and r["model"]==name and r["phase"]==phase]
    names=["hybrid","enkf","enkf96","snapshot","open_loop","R_only"]
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    colors=["tab:green" if r["name"]==winner else "tab:blue" if r["eligible"] else "0.65" for r in val]
    ax[0].bar([r["name"] for r in val],[r["mean_nlpd"] for r in val],color=colors)
    ax[0].tick_params(axis="x",rotation=45);ax[0].set_ylabel("Validation time-mean full NLPD")
    ax[1].axhspan(.85,.95,color="0.9")
    for k,m in (("final_full_coverage","o"),("final_resolved_coverage","x")):
        ax[1].scatter([r["name"] for r in val],[r[k] for r in val],marker=m,label=k,c=colors)
    ax[1].tick_params(axis="x",rotation=45);ax[1].set_ylabel("Final validation coverage");ax[1].legend(fontsize=8)
    fig.savefig(out/"validation_selection.png",dpi=180);plt.close(fig)
    for budget in result["config"]["budgets"]:
        fig,ax=plt.subplots(2,2,figsize=(11,8),layout="constrained")
        for a,k in zip(ax.flat,("full_rmse","full_nlpd","full_coverage90","resolved_coverage90")):
            for name in names:
                rr=sel(budget,name)
                a.plot([r["time"] for r in rr],[r[k] for r in rr],label=name)
            if "coverage" in k:a.axhline(.9,ls=":",color="black")
            a.set(xlabel="Time",ylabel=k.replace("_"," "),title=f"{budget} sensors");a.legend(fontsize=8)
        fig.savefig(out/f"test_{budget}_sensors.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for a,k in zip(ax,("full_rmse","full_coverage90","resolved_coverage90")):
        for name in ("hybrid","enkf","enkf96"):
            for phase,ls in (("analysis","-"),("forecast","--")):
                rr=sel(b,name,phase)
                a.plot([r["time"] for r in rr],[r[k] for r in rr],ls,label=name+" "+phase)
        if "coverage" in k:a.axhline(.9,ls=":",color="black")
        a.set(xlabel="Time",ylabel=k);a.legend(fontsize=7)
    fig.savefig(out/"forecast_analysis.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for a,k in zip(ax,("nis","energy","enstrophy")):
        for name in ("hybrid","enkf","enkf96","R_only"):
            rr=sel(b,name);a.plot([r["time"] for r in rr],[r[k] for r in rr],label=name)
        if k=="nis":a.axhline(1,ls=":",color="black")
        else:a.plot([r["time"] for r in rr],[r["truth_resolved_"+k] for r in rr],"k:",label="truth")
        a.set(xlabel="Time",ylabel=k);a.legend(fontsize=8)
    fig.savefig(out/"physical_innovation.png",dpi=180);plt.close(fig)
    ex=result["examples"][str(b)];truth=np.array(ex["truth"]).reshape(24,24,2)[...,0]
    fig,ax=plt.subplots(3,3,figsize=(10,9),layout="constrained")
    lim=max(abs(truth).max(),1.)
    sites=np.array(ex["sites"])
    for j,name in enumerate(("snapshot","enkf","hybrid")):
        e=ex["models"][name]
        mean=np.array(e["mean"]).reshape(24,24,2)[...,0]
        std=np.array(e["std"]).reshape(24,24,2)[...,0]
        for i,(arr,label) in enumerate(((mean,"mean u"),(abs(mean-truth),"absolute error"),(std,"approx. full std"))):
            a=ax[i,j];im=a.imshow(arr.T,origin="lower",cmap="RdBu_r" if i==0 else "viridis",
                                  **({"vmin":-lim,"vmax":lim} if i==0 else {"vmin":0}))
            a.scatter(sites//24,sites%24,c="black",s=5);a.set_title(name+" "+label,fontsize=9)
            fig.colorbar(im,ax=a,shrink=.7)
    fig.savefig(out/"final_field.png",dpi=180);plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("input",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    plot(json.loads(a.input.read_text()),a.out)
