"""Render reproducible figures from the JSON study; no new random sampling."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def plot(result, out):
    out.mkdir(parents=True,exist_ok=True)
    rows=result["summary"]
    models=["truncated","independent","white_residual","spectral_learned","oracle"]
    labels=["Truncated","Independent","White residual","Spectral learned","Oracle"]
    budgets=result["config"]["budgets"]
    lookup={(r["scenario"],r["budget"],r["model"]):r for r in rows}
    fit=result["fit"]
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for axis,x,y,est,label in [(ax[0],"grid","nll","spectral_std","Spectral amplitude"),(ax[1],"white_grid","white_nll","white_std","White residual std")]:
        axis.plot(fit[x],fit[y]);axis.axvline(fit[est],ls="--");axis.set(xlabel=label,ylabel="Training NLL above minimum",ylim=(0,100))
    fig.savefig(out/"training_likelihood.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(14,4),layout="constrained")
    for axis,key,title in zip(ax,["rmse","coverage90","nlpd"],["Held-out RMSE","90% latent coverage","Marginal negative log density"]):
        for model,label in zip(models,labels):
            r=[lookup["in_distribution",b,model] for b in budgets]
            y=np.array([x[key] for x in r]);ci=np.array([x[key+"_ci95"] for x in r])
            axis.plot(budgets,y,"o-",label=label);axis.fill_between(budgets,ci[:,0],ci[:,1],alpha=.10)
        axis.set(xlabel="Two-component sensors",ylabel=title)
        if key=="coverage90": axis.axhline(.9,ls=":",color="black")
    ax[0].legend(fontsize=8);fig.savefig(out/"sensor_budget.png",dpi=180);plt.close(fig)
    scenarios=list(dict.fromkeys(r["scenario"] for r in rows))
    n=max(budgets)
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for axis,key,title in zip(ax,["coverage90","nlpd"],["90% coverage","Marginal negative log density"]):
        data=np.array([[lookup[s,n,m][key] for m in models] for s in scenarios])
        image=axis.imshow(data,aspect="auto",cmap="viridis")
        for i,j in np.ndindex(data.shape):
            axis.text(j,i,f"{data[i,j]:.2f}",ha="center",va="center",color="white" if image.norm(data[i,j])<.55 else "black",fontsize=8)
        axis.set_xticks(range(len(models)),labels,rotation=35,ha="right");axis.set_yticks(range(len(scenarios)),[s.replace("_"," ") for s in scenarios]);axis.set_title(title);fig.colorbar(image,ax=axis,shrink=.7)
    fig.savefig(out/"stress_tests.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for axis,scenario in zip(ax,["in_distribution","shifted_band"]):
        for m,label in zip(models,labels):
            r=lookup[scenario,n,m]
            axis.plot([.5,.8,.9,.95],[r["coverage"+str(k)] for k in (50,80,90,95)],"o-",label=label)
        axis.plot([.45,1],[.45,1],"k:");axis.set(xlim=(.45,1),ylim=(0,1),xlabel="Nominal coverage",ylabel="Empirical coverage",title=scenario.replace("_"," "))
    ax[0].legend(fontsize=8);fig.savefig(out/"calibration.png",dpi=180);plt.close(fig)
    for scenario,example in result["examples"].items():
        truth=np.array(example["truth"])[::2].reshape(24,24)
        lim=max(np.max(abs(truth)),1.)
        sites=np.array(example["sites"])
        fig,ax=plt.subplots(3,3,figsize=(10,9),layout="constrained")
        for i,m in enumerate(["truncated","white_residual","spectral_learned"]):
            e=example[m];mean=np.array(e["mean"])[::2].reshape(24,24)
            std=np.full(1152,np.nan);std[e["test"]]=e["std"]
            for j,(arr,title) in enumerate([(mean,"Mean u"),(abs(mean-truth),"Absolute error"),(std[::2].reshape(24,24),"Latent std (held-out)")]):
                image=ax[i,j].imshow(arr.T,origin="lower",cmap="RdBu_r" if j==0 else "viridis",**({"vmin":-lim,"vmax":lim} if j==0 else {"vmin":0}))
                ax[i,j].scatter(sites//24,sites%24,s=5,c="black")
                ax[i,j].set_title(m.replace("_"," ")+" / "+title,fontsize=9);fig.colorbar(image,ax=ax[i,j],shrink=.7)
        fig.savefig(out/("field_"+scenario+".png"),dpi=180);plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("input",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    plot(json.loads(a.input.read_text()),a.out)
