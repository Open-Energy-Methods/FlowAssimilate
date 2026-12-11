import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def plot(r,out):
    out.mkdir(parents=True,exist_ok=True)
    rr=r["records"]
    if rr:
        fig,ax=plt.subplots(1,3,figsize=(12,4),layout="constrained")
        for a,k in zip(ax,("raw_enstrophy","energy","excluded_vorticity_fraction")):
            for i in r["sampled_trajectories"]:
                rows=[x for x in rr if x["trajectory"]==i]
                a.plot([x["time"] for x in rows],[x[k] for x in rows],"o-")
            a.set(xlabel="Stored time",ylabel=k.replace("_"," "))
        fig.suptitle("Published scalar vorticity; energy inferred at zero mean velocity")
        fig.savefig(out/"scalar_diagnostics.png",dpi=180);plt.close(fig)
    pp=r["forecast_pilot"]["records"]
    if pp:
        fig,ax=plt.subplots(1,2,figsize=(9,4),layout="constrained")
        for a,sign in zip(ax,(1.,-1.)):
            rows=[x for x in pp if x["sign"]==sign]
            for i in sorted(set(x["trajectory"] for x in rows)):
                q=[x for x in rows if x["trajectory"]==i]
                a.plot([x["elapsed"] for x in q],[x["resolved_vorticity_relative_error"] for x in q],"o-",label="solver" if i==rows[0]["trajectory"] else None)
                a.plot([x["elapsed"] for x in q],[x["persistence_relative_error"] for x in q],"--",label="persistence" if i==rows[0]["trajectory"] else None)
            a.set(title=f"Vorticity sign {sign:+g}",xlabel="Elapsed time",ylabel="Relative resolved error");a.legend()
        fig.savefig(out/"forward_diagnostic.png",dpi=180);plt.close(fig)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("input",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    plot(json.loads(a.input.read_text()),a.output)
