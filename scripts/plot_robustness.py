import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def plot(r,out):
    out.mkdir(parents=True,exist_ok=True)
    rows=r["summary"];m=r["lock"]["manifest"];table=m["validation_table"]
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    labels=[str(x["candidate"]) for x in table]
    colors=["tab:green" if x["index"]==m["selection"]["index"] else "0.5" for x in table]
    ax[0].bar(labels,[x["mean_nlpd"] for x in table],color=colors);ax[0].tick_params(axis="x",rotation=45)
    ax[0].set_ylabel("Validation mean full NLPD")
    ax[1].axhspan(.85,.95,color="0.9")
    for key in table[0]["groups"]:
        ax[1].plot(labels,[x["groups"][key]["full"] for x in table],"o-",label=key)
    ax[1].tick_params(axis="x",rotation=45);ax[1].set_ylabel("Late-time 90% coverage");ax[1].legend(fontsize=7)
    fig.savefig(out/"validation.png",dpi=180);plt.close(fig)
    for scenario in m["scenarios"]:
        fig,ax=plt.subplots(2,2,figsize=(11,8),layout="constrained")
        for a,k in zip(ax.flat,("full_rmse","full_nlpd","full_coverage90","full_width90")):
            for name in ("selected","frozen","enkf","snapshot","open_loop"):
                for phase,ls in (("forecast","--"),("analysis","-")):
                    rr=[x for x in rows if x["budget"]==24 and x["scenario"]==scenario and x["model"]==name and x["phase"]==phase]
                    if rr:a.plot([x["step"]+1 for x in rr],[x[k] for x in rr],ls,marker="." if phase=="analysis" else None,label=name+" "+phase)
            if "coverage" in k:a.axhline(.9,ls=":",color="black")
            if scenario=="outage":a.axvspan(13,17,alpha=.12,color="gray")
            a.set(xlabel="Stored time",ylabel=k);a.legend(fontsize=6,ncol=2)
        fig.suptitle(scenario+" | 24 sensors")
        fig.savefig(out/(scenario+".png"),dpi=180);plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(10,8),layout="constrained")
    for a,sc in zip(ax.flat,m["scenarios"]):
        for name in ("selected","frozen","enkf"):
            for phase,ls in (("forecast","--"),("analysis","-")):
                rr=[x for x in rows if x["budget"]==24 and x["scenario"]==sc and x["model"]==name and x["phase"]==phase and x["step"]>=6]
                if rr:a.plot([.50,.80,.90,.95],[np.mean([x[f"full_coverage{l}"] for x in rr]) for l in (50,80,90,95)],ls,marker="o",label=name+" "+phase)
        a.plot([.5,1],[.5,1],"k:");a.set(title=sc,xlabel="Nominal coverage",ylabel="Observed coverage",xlim=(.5,1),ylim=(.3,1));a.legend(fontsize=7)
    fig.savefig(out/"reliability.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for a,phase in zip(ax,("forecast","analysis")):
        for name in ("selected","frozen","enkf"):
            rr=[x for x in rows if x["budget"]==24 and x["scenario"]=="nominal" and x["model"]==name and x["phase"]==phase and x["step"]>=6]
            a.plot(np.arange(10)/10+.05,np.mean([x["full_pit"] for x in rr],axis=0),"o-",label=name)
        a.axhline(.1,ls=":",color="black");a.set(title=phase,xlabel="PIT bin",ylabel="Fraction");a.legend()
    fig.savefig(out/"pit.png",dpi=180);plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("input",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    plot(json.loads(a.input.read_text()),a.out)
