"""Verification and independently discretized forecast benchmark."""
import argparse,json,platform,time
from pathlib import Path
import numpy as np
from .navier_stokes import PeriodicNS,transfer_grid,taylor_green,initial_state


def velocity_error(s,a,b):
    u,v=s.velocity(a-b)
    return float(np.sqrt(np.mean(u*u+v*v)))


def snapshot(s,w,n=24):
    if s.n%n:
        raise ValueError("comparison grid must divide source grid")
    stride=s.n//n
    return np.stack([a[::stride,::stride] for a in s.velocity(w)],axis=-1)


def trajectory(s,w,times,dt,adaptive=True):
    result=[w.copy()];steps=0;mind=np.inf;maxd=0.
    for a,b in zip(times[:-1],times[1:]):
        w,info=s.advance(w,float(b-a),dt,adaptive=adaptive)
        steps+=info["steps"];mind=min(mind,info["min_dt"]);maxd=max(maxd,info["max_dt"])
        result.append(w.copy())
    return result,dict(steps=steps,min_dt=float(mind),max_dt=float(maxd))


def verify():
    tg=[]
    # Higher mode makes temporal errors resolvable above roundoff.
    for n in (24,48):
        s=PeriodicNS(n,.08)
        w0=taylor_green(s,mode=3)
        for dt in (.08,.04,.02,.01):
            w,info=s.advance(w0,.8,dt,adaptive=False)
            exact=taylor_green(s,.8,mode=3)
            e,z,p=s.invariants(w);ee,zz,pp=s.invariants(exact)
            tg.append(dict(n=n,dt=dt,velocity_rms_error=velocity_error(s,w,exact),
                           vorticity_rms_error=float(np.sqrt(np.sum(abs(w-exact)**2))),
                           energy_relative_error=abs(e-ee)/ee,enstrophy_relative_error=abs(z-zz)/zz,
                           divergence_rms=s.divergence_rms(w),**info))
    orders=[]
    for n in (24,48):
        v=[x["velocity_rms_error"] for x in tg if x["n"]==n]
        orders.append(dict(n=n,orders=np.log2(np.array(v[:-1])/v[1:]).tolist()))
    s=PeriodicNS(48,.01);w=initial_state(s,1821)
    r=s.nonlinear(w);e,z,p=s.invariants(w)
    de,dz=s.transfer(w);rhs=s.rhs(w)
    energy_rate=float(np.vdot(w*s.inv_k2,rhs).real)
    enstrophy_rate=float(np.vdot(w,rhs).real)
    # Independent physical derivative of velocity to check the curl/Poisson sign.
    u,v=s.velocity_hat(w)
    curl=1j*s.kx*v-1j*s.ky*u
    checks=dict(curl_relative=float(np.linalg.norm(curl-w)/np.linalg.norm(w)),
                divergence_rms=s.divergence_rms(w),zero_mode=float(abs(rhs[0,0])),
                nonlinear_outside_mask=float(np.max(abs(r[~s.mask]))),
                nonlinear_energy_rate=de,nonlinear_enstrophy_rate=dz,
                energy_budget_residual=energy_rate+2*s.nu*z,
                enstrophy_budget_residual=enstrophy_rate+2*s.nu*p,
                initial_energy=e,initial_enstrophy=z)
    assert all(min(x["orders"])>3.8 for x in orders),orders
    assert max(x["divergence_rms"] for x in tg)<1e-12
    assert max(abs(checks[k]) for k in ("curl_relative","divergence_rms","zero_mode",
         "nonlinear_outside_mask","nonlinear_energy_rate","nonlinear_enstrophy_rate",
         "energy_budget_residual","enstrophy_budget_residual"))<1e-9,checks
    return dict(taylor_green=tg,temporal_orders=orders,instantaneous_checks=checks)


def convergence(seeds=(81,82),nu=.01):
    """Compare same initial continuous state, same physical times, no sensors."""
    times=np.linspace(0,1,6)
    solvers={n:PeriodicNS(n,nu) for n in (48,96,144)}
    records=[]
    for seed in seeds:
        fine=solvers[144];w0=initial_state(fine,seed)
        ref,_=trajectory(fine,w0,times,.0025)
        for n,dt in ((48,.005),(96,.005),(96,.0025)):
            s=solvers[n]
            states,_=trajectory(s,transfer_grid(w0,fine,s),times,dt)
            for t,w,r in zip(times,states,ref):
                rp=transfer_grid(r,fine,s)
                records.append(dict(seed=seed,n=n,dt=dt,time=float(t),
                    resolved_velocity_rms_error=velocity_error(s,w,rp),
                    sampled_velocity_rms_error=float(np.sqrt(np.mean(np.sum((snapshot(s,w)-snapshot(fine,r))**2,axis=-1)))),
                    reference_tail_rms=float(np.sqrt(max(0.,2*(fine.invariants(r)[0]-s.invariants(rp)[0]))))))
    # Isolate temporal step refinement on the same grid from spatial refinement.
    temporal=[]
    for seed in seeds:
        s=solvers[96];w0=initial_state(s,seed)
        a,_=trajectory(s,w0,times,.005)
        b,_=trajectory(s,w0,times,.0025)
        temporal.append(dict(seed=seed,final_velocity_rms_error=velocity_error(s,a[-1],b[-1])))
    final=[r for r in records if r["time"]==1.]
    gate=dict(max_96_vs_144_sampled=max(r["sampled_velocity_rms_error"] for r in final if r["n"]==96 and r["dt"]==.0025),
              max_96_time_refinement=max(r["final_velocity_rms_error"] for r in temporal))
    # Predeclared absolute error tolerances relative to initial RMS velocity ~1.
    gate["passed"]=gate["max_96_vs_144_sampled"]<.015 and gate["max_96_time_refinement"]<.001
    assert gate["passed"],gate
    return dict(records=records,temporal_refinement=temporal,gate=gate)


def forecasts(trials=8,seed=20261214,nu=.01):
    """Perfect projected initial conditions, then open-loop forecast.

    The initial projection is a diagnostic privilege, not available in practice.
    Errors include omitted scales; also score common retained spectrum.
    """
    times=np.linspace(0,1,11)
    rng=np.random.default_rng(seed)
    seeds=rng.integers(0,2**31,size=trials).tolist()
    truth=PeriodicNS(96,nu);records=[];examples={}
    for i,case in enumerate(seeds):
        w0=initial_state(truth,case)
        truth_states,info=trajectory(truth,w0,times,.005)
        for n,dt in ((24,.02),(48,.01)):
            s=PeriodicNS(n,nu);initial=transfer_grid(w0,truth,s)
            states,steps=trajectory(s,initial,times,dt)
            for t,w,r in zip(times,states,truth_states):
                target=snapshot(truth,r);pred=snapshot(s,w)
                projected=transfer_grid(r,truth,s)
                e,z,p=s.invariants(w);er,zr,pr=truth.invariants(r)
                ep,zp,pp=s.invariants(projected)
                records.append(dict(trial=i,seed=case,n=n,time=float(t),
                    sampled_velocity_rms_error=float(np.sqrt(np.mean(np.sum((pred-target)**2,axis=-1)))),
                    resolved_velocity_rms_error=velocity_error(s,w,projected),
                    omitted_velocity_rms=float(np.sqrt(max(0.,2*(er-ep)))),
                    persistence_velocity_rms_error=float(np.sqrt(np.mean(np.sum((snapshot(s,initial)-target)**2,axis=-1)))),
                    energy=e,truth_energy=er,projected_truth_energy=ep,
                    enstrophy=z,truth_enstrophy=zr,projected_truth_enstrophy=zp,
                    divergence_rms=s.divergence_rms(w),steps=steps["steps"]))
            if i==0:
                examples[str(n)]={"vorticity":s.ifft(states[-1]).tolist(),
                                  "velocity":snapshot(s,states[-1]).tolist()}
                examples["truth"]={"vorticity":truth.ifft(truth_states[-1]).tolist(),
                                   "velocity":snapshot(truth,truth_states[-1]).tolist()}
    summary=[]
    idx=np.random.default_rng(seed+1).integers(0,trials,(2000,trials))
    keys=("sampled_velocity_rms_error","resolved_velocity_rms_error","omitted_velocity_rms",
          "persistence_velocity_rms_error","energy","truth_energy","projected_truth_energy",
          "enstrophy","truth_enstrophy","projected_truth_enstrophy","divergence_rms")
    for n in (24,48):
        for t in times:
            rows=[r for r in records if r["n"]==n and r["time"]==t]
            row=dict(n=n,time=float(t))
            for key in keys:
                a=np.array([r[key] for r in rows])
                row[key]=float(a.mean())
                row[key+"_ci95"]=np.quantile(a[idx].mean(1),[.025,.975]).tolist()
            summary.append(row)
    paired=[]
    for t in times:
        a=np.array([r["sampled_velocity_rms_error"] for r in records if r["n"]==24 and r["time"]==t])
        b=np.array([r["sampled_velocity_rms_error"] for r in records if r["n"]==48 and r["time"]==t])
        d=a-b
        paired.append(dict(time=float(t),coarse_minus_medium=float(d.mean()),ci95=np.quantile(d[idx].mean(1),[.025,.975]).tolist()))
    return dict(records=records,summary=summary,paired=paired,examples=examples,seeds=seeds)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials",type=int,default=8)
    p.add_argument("--output",type=Path,default=Path("results/dynamics.json"))
    a=p.parse_args()
    if a.trials<1: p.error("positive trials required")
    start=time.perf_counter()
    v=verify();c=convergence();f=forecasts(a.trials)
    result=dict(config=dict(nu=.01,domain="0..2pi periodic",trials=a.trials,seed=20261214,
        python=platform.python_version(),numpy=np.__version__,elapsed_seconds=time.perf_counter()-start),
        verification=v,convergence=c,forecast=f)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,allow_nan=False)+"\n",encoding="utf-8")
    print("CONFIG",json.dumps(result["config"]))
    print("VERIFY",json.dumps(v))
    print("CONVERGENCE",json.dumps(c["gate"]))
    for row in f["summary"]:
        if row["time"] in (0.,.5,1.):
            print("FORECAST",json.dumps(row))
    print("PAIRED",json.dumps(f["paired"][-1]))


if __name__=="__main__":
    main()
