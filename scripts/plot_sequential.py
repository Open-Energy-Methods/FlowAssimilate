"""Generate all sequential assimilation study figures from JSON."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(result,out):
    out.mkdir(parents=True,exist_ok=True)
    rows=result["summary"];budgets=result["config"]["budgets"];b=max(budgets)
    names=["enkf","R_only","no_discrepancy","open_loop","snapshot","persistence"]
    def select(budget,model,phase="analysis"):
        return [r for r in rows if r["budget"]==budget and r["model"]==model and r["phase"]==phase]
    fig,ax=plt.subplots(len(budgets),2,figsize=(11,4*len(budgets)),squeeze=False,layout="constrained")
    for j,budget in enumerate(budgets):
        for a,k in zip(ax[j],("full_rmse","resolved_rmse")):
            for name in names:
                rr=select(budget,name)
                a.plot([r["time"] for r in rr],[r[k] for r in rr],label=name)
            rr=select(budget,"enkf","forecast")
            a.plot([r["time"] for r in rr],[r[k] for r in rr],"k--",label="enkf forecast")
            a.set(xlabel="Time",ylabel=k.replace("_"," "),title=f"{budget} sensors")
            a.legend(fontsize=8)
    fig.savefig(out/"forecast_analysis_error.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(11,8),layout="constrained")
    for a,k in zip(ax.flat,("full_coverage90","resolved_coverage90","full_nlpd","full_width90")):
        for name in names:
            rr=select(b,name);a.plot([r["time"] for r in rr],[r[k] for r in rr],label=name)
        if "coverage" in k:a.axhline(.9,ls=":",color="black")
        a.set(xlabel="Time",ylabel=k.replace("_"," "));a.legend(fontsize=8)
    fig.savefig(out/"calibration.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for a,k in zip(ax,("energy","enstrophy")):
        for name in names:
            rr=select(b,name);a.plot([r["time"] for r in rr],[r[k] for r in rr],label=name)
        a.plot([r["time"] for r in rr],[r["truth_resolved_"+k] for r in rr],"k:",label="resolved truth")
        a.set(xlabel="Time",ylabel=k);a.legend(fontsize=8)
    fig.savefig(out/"physical_diagnostics.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for name in ["enkf24","enkf","enkf96","inflated"]:
        rr=select(b,name)
        for a,k in zip(ax,("full_rmse","full_coverage90")):
            a.plot([r["time"] for r in rr],[r[k] for r in rr],label=name)
            a.set(xlabel="Time",ylabel=k);a.legend(fontsize=8)
    ax[1].axhline(.9,ls=":",color="black")
    fig.savefig(out/"ensemble_sensitivity.png",dpi=180);plt.close(fig)
    ex=result["examples"][str(b)];truth=np.array(ex["truth"]).reshape(24,24,2)[...,0]
    fig,ax=plt.subplots(3,3,figsize=(10,9),layout="constrained")
    lim=max(abs(truth).max(),1.)
    sites=np.array(ex["sites"])
    for j,name in enumerate(("open_loop","snapshot","enkf")):
        e=ex["models"][name]
        mean=np.array(e["mean"]).reshape(24,24,2)[...,0]
        std=np.array(e["std"]).reshape(24,24,2)[...,0]
        for i,(arr,label) in enumerate(((mean,"mean u"),(abs(mean-truth),"absolute error"),(std,"approx. full std"))):
            a=ax[i,j];im=a.imshow(arr.T,origin="lower",cmap="RdBu_r" if i==0 else "viridis",
                                  **({"vmin":-lim,"vmax":lim} if i==0 else {"vmin":0}))
            a.scatter(sites//24,sites%24,c="black",s=5);a.set_title(name+" "+label,fontsize=9)
            fig.colorbar(im,ax=a,shrink=.7)
    fig.savefig(out/"final_field.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for name in ("enkf","R_only","no_discrepancy","inflated"):
        rr=select(b,name);ax[0].plot([r["time"] for r in rr],[r["nis"] for r in rr],label=name)
    ax[0].axhline(1,ls=":",color="black");ax[0].set(xlabel="Time",ylabel="Normalized innovation squared / dimension");ax[0].legend(fontsize=8)
    ax[1].plot(np.linspace(0,1,11),result["training"]["omitted_component_rms"],"o-")
    ax[1].set(xlabel="Time",ylabel="Training omitted velocity component RMS")
    fig.savefig(out/"innovation_discrepancy.png",dpi=180);plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("input",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    plot(json.loads(a.input.read_text()),a.out)
