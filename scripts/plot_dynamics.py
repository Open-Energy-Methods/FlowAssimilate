"""Reproduce solver verification and forecast figures from study JSON."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(result,out):
    out.mkdir(parents=True,exist_ok=True)
    v=result["verification"];f=result["forecast"];c=result["convergence"]
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for n in (24,48):
        rows=[r for r in v["taylor_green"] if r["n"]==n]
        for a,k in zip(ax,("velocity_rms_error","energy_relative_error")):
            a.loglog([r["dt"] for r in rows],[r[k] for r in rows],"o-",label=f"N={n}")
    rows=[r for r in v["taylor_green"] if r["n"]==24]
    dt=np.array([r["dt"] for r in rows])
    ax[0].loglog(dt,rows[0]["velocity_rms_error"]*(dt/dt[0])**4,"k:",label="order 4")
    for a,t in zip(ax,("Velocity RMS error","Relative energy error")):
        a.set(xlabel="RK4 step",ylabel=t);a.legend()
    fig.savefig(out/"taylor_green.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for n in (24,48):
        rows=[r for r in f["summary"] if r["n"]==n]
        t=[r["time"] for r in rows]
        for k,ls in (("sampled_velocity_rms_error","-"),("resolved_velocity_rms_error","--"),("persistence_velocity_rms_error",":")):
            ax[0].plot(t,[r[k] for r in rows],ls,label=f"N={n} {k.split('_')[0]}")
        k="sampled_velocity_rms_error";ci=np.array([r[k+"_ci95"] for r in rows])
        ax[0].fill_between(t,ci[:,0],ci[:,1],alpha=.1)
        ax[1].plot(t,[r["omitted_velocity_rms"] for r in rows],label=f"N={n}")
    ax[0].set(xlabel="Time",ylabel="Velocity RMS error");ax[0].legend(fontsize=8)
    ax[1].set(xlabel="Time",ylabel="Truth energy in omitted modes (velocity RMS)");ax[1].legend()
    fig.savefig(out/"forecast_errors.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for a,key in zip(ax,("energy","enstrophy")):
        for n in (24,48):
            rows=[r for r in f["summary"] if r["n"]==n]
            t=[r["time"] for r in rows]
            a.plot(t,[r[key] for r in rows],label=f"N={n}")
            a.plot(t,[r["projected_truth_"+key] for r in rows],"--",label=f"truth projected to {n}")
        a.plot(t,[r["truth_"+key] for r in rows],"k:",label="N=96 truth")
        a.set(xlabel="Time",ylabel=key.capitalize());a.legend(fontsize=8)
    fig.savefig(out/"energy_enstrophy.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(11,4),layout="constrained")
    ex=f["examples"];lim=max(np.max(abs(np.array(ex[k]["vorticity"]))) for k in ("truth","24","48"))
    for a,k in zip(ax,("truth","24","48")):
        im=a.imshow(np.array(ex[k]["vorticity"]).T,origin="lower",extent=(0,2*np.pi,0,2*np.pi),cmap="RdBu_r",vmin=-lim,vmax=lim)
        a.set(title="N=96 truth" if k=="truth" else "N="+k+" forecast",xlabel="x",ylabel="y")
    fig.colorbar(im,ax=ax,shrink=.75,label="Vorticity")
    fig.savefig(out/"vorticity_fields.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4),layout="constrained")
    for n,dt in ((48,.005),(96,.005),(96,.0025)):
        rows=[r for r in c["records"] if r["n"]==n and r["dt"]==dt]
        ts=sorted(set(r["time"] for r in rows))
        err=[np.mean([r["sampled_velocity_rms_error"] for r in rows if r["time"]==t]) for t in ts]
        ax.semilogy(ts[1:],err[1:],"o-",label=f"N={n}, cap={dt}")
    ax.set(xlabel="Time",ylabel="RMS error vs N=144 reference");ax.legend()
    fig.savefig(out/"truth_convergence.png",dpi=180);plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("input",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    plot(json.loads(a.input.read_text()),a.out)
