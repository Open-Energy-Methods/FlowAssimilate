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
    cp=r.get("coordinate_pilot",{}).get("records",[])
    if cp:
        import numpy as np
        fig,ax=plt.subplots(1,2,figsize=(11,4),layout="constrained")
        for a,name in zip(ax,("stored_coordinates","nominal_uniform")):
            for sign in (1.,-1.):
                rr=[x for x in cp if x["hypothesis"]==name and x["sign"]==sign]
                ts=sorted(set(x["elapsed"] for x in rr))
                a.plot(ts,[np.mean([x["forecast_relative_rmse"] for x in rr if x["elapsed"]==t]) for t in ts],"o-",label=f"solver sign {sign:+g}")
                if sign==1.:
                    a.plot(ts,[np.mean([x["persistence_relative_rmse"] for x in rr if x["elapsed"]==t]) for t in ts],"--",label="persistence")
            a.set(title=name,xlabel="Elapsed stored time",ylabel="Relative raw vorticity RMSE");a.legend()
        fig.savefig(out/"coordinate_hypotheses.png",dpi=180);plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("input",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    plot(json.loads(a.input.read_text()),a.output)
