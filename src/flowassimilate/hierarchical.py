"""Finite hierarchical Gaussian mixture over discrepancy bands, amplitude and noise.

Synthetic, periodic stationary fields. Exact finite-mixture marginal scores;
quantiles computed by bracketed bisection, not moment matching.
"""
import argparse
import json
import platform
import time
from pathlib import Path
import numpy as np
import scipy
from scipy.linalg import solve_triangular
from scipy.special import ndtr, logsumexp
from .discrepancy import geometry, scalar_indices, training_data, fit_scale, combine, posterior, metrics

AMPLITUDES = (.5, 1., 1.5, 2., 3.)
# Mixed band uses equal expected energy in each band at the given total amplitude.
STATES = [('absent', 0., 0., 0.)] + [
    (name, amp, a*amp, b*amp)
    for name,a,b in [('A',1.,0.),('B',0.,1.),('mixed',2**-.5,2**-.5)]
    for amp in AMPLITUDES]
NOISE_GRID = (.05, .15, .30)
SCENARIOS = {
    'nominal': (1.,0.,.15),
    'low_noise': (1.,0.,.05),
    'high_noise': (1.,0.,.30),
    'absent': (0.,0.,.15),
    'strong': (2.,0.,.15),
    'shifted': (0.,1.,.15),
    'mixed_off_grid': (.8,1.2,.15),
}


def hyperprior(fit=None):
    """Weak prior: equal mass on four band classes, uniform amplitudes per class.

    Informed prior is a declared 50:50 mixture of weak prior and a broad
    training-informed A-band amplitude distribution. Not a learned class prior.
    """
    weak = np.array([.25]+[.25/len(AMPLITUDES)]*(len(STATES)-1))
    if fit is None:
        return weak
    informed = np.array([np.exp(-.5*((amp-fit)/.5)**2) if name=='A' else 0.
                         for name,amp,_,_ in STATES])
    informed /= informed.sum()
    return .5*weak + .5*informed


def kernels(geo, obs, test):
    result=[]
    for name in ('low','high','shifted'):
        b=geo[name][0]
        h,g=b[obs],b[test]
        result.append((h@h.T, g@h.T, np.einsum('ij,ij->i',g,g)))
    return tuple(np.stack([v[j] for v in result]) for j in range(3))


def component_bank(k, y, sigmas):
    """Gaussian evidence and conditional predictions for every candidate.

    Uses covariance directly, with known independent measurement noise.
    Posterior means are linear combinations of divergence-free kernel columns.
    """
    koo,kto,diag=k
    eye=np.eye(len(y))
    ms,vs,logs,states,noises=[],[],[],[],[]
    for sigma in sigmas:
        if sigma<=0:
            raise ValueError('positive sensor noise required')
        for i,(_,_,a,b) in enumerate(STATES):
            cov=koo[0]+a*a*koo[1]+b*b*koo[2]+sigma*sigma*eye
            cross=kto[0]+a*a*kto[1]+b*b*kto[2]
            l=np.linalg.cholesky(cov)
            z=solve_triangular(l,y,lower=True,check_finite=False)
            w=solve_triangular(l,cross.T,lower=True,check_finite=False)
            v=diag[0]+a*a*diag[1]+b*b*diag[2]-np.einsum('ij,ij->j',w,w)
            if np.min(v)<-1e-9:
                raise ArithmeticError('negative conditional variance')
            ms.append(z@w);vs.append(np.maximum(v,1e-14))
            logs.append(-.5*(z@z)-np.log(np.diag(l)).sum())
            states.append(i);noises.append(sigma)
    return tuple(np.asarray(x) for x in (ms,vs,logs,states,noises))


def weights(loge, prior, states):
    """Uniform independent noise prior when multiple noise candidates supplied."""
    p=np.asarray(prior)
    if np.any(p<=0) or not np.isclose(p.sum(),1):
        raise ValueError('positive normalized prior required')
    logw=loge+np.log(p[states])
    return np.exp(logw-logsumexp(logw))


def mixture_cdf(x,m,v,w):
    return w@ndtr((x-m)/np.sqrt(v))


def quantiles(m,v,w,probs=(.05,.95),iterations=24):
    """Invert exact finite-mixture marginal CDF to numerical tolerance."""
    sd=np.sqrt(v)
    lower=(m-10*sd).min(axis=0)
    upper=(m+10*sd).max(axis=0)
    out=[]
    for prob in probs:
        lo,hi=lower.copy(),upper.copy()
        for _ in range(iterations):
            mid=(lo+hi)*.5
            above=(w@ndtr((mid-m)/sd))>=prob
            hi=np.where(above,mid,hi)
            lo=np.where(above,lo,mid)
        out.append((lo+hi)*.5)
    return np.array(out)


def mixture_metrics(truth,m,v,w):
    mean=w@m
    logpdf=-.5*(np.log(2*np.pi*v)+(truth-m)**2/v)
    pit=mixture_cdf(truth,m,v,w)
    q=quantiles(m,v,w)
    out=dict(rmse=float(np.sqrt(np.mean((truth-mean)**2))),
             nlpd=float(-np.mean(logsumexp(logpdf+np.log(np.maximum(w,1e-300))[:,None],axis=0))),
             width90=float(np.mean(q[1]-q[0])),
             pit_mean=float(pit.mean()))
    for p in (50,80,90,95):
        a=(1-p/100)/2
        out[f'coverage{p}']=float(np.mean((pit>=a)&(pit<=1-a)))
    # All component means and every mixture draw are analytically divergence-free.
    return out


def diagnostics(w,states,noises):
    mass={name:float(w[[STATES[i][0]==name for i in states]].sum())
          for name in ('absent','A','B','mixed')}
    mass['strong_mass']=float(w[[STATES[i][1]>=2 for i in states]].sum())
    mass['amplitude_mean']=float(w@np.array([STATES[i][1] for i in states]))
    mass['noise_mean']=float(w@noises)
    mass['entropy']=float(-np.sum(w*np.log(np.maximum(w,1e-300))))
    return mass


def two_band(low,high,shift,a,b):
    return tuple(np.column_stack((x,a*y,b*z)) for x,y,z in zip(low,high,shift))


def run(ntrain=48,trials=40,repeats=2,seed=20261213,budgets=(4,12,32)):
    if min(ntrain,trials,repeats)<1 or not budgets or min(budgets)<1 or max(budgets)>=576:
        raise ValueError('invalid study sizes')
    start=time.perf_counter()
    points,geo=geometry()
    low,high,shift=geo['low'],geo['high'],geo['shifted']
    root=np.random.SeedSequence(seed)
    streams=root.spawn(2*repeats+1)
    records,diag,fit_records=[],[],[]
    for rep in range(repeats):
        trng=np.random.default_rng(streams[2*rep])
        rng=np.random.default_rng(streams[2*rep+1])
        training=training_data(trng,low[0],high[0],ntrain)
        fit,_=fit_scale(training,np.linspace(0,2.5,101))
        white,_=fit_scale(training,np.linspace(0,1.5,101),white=True)
        fit_records.append(dict(replicate=rep,spectral_std=fit,white_std=white))
        learned=combine(low,high,fit)
        for t in range(trials):
            coeff=[rng.standard_normal(b[0].shape[1]) for b in (low,high,shift)]
            fields=[b[0]@a for b,a in zip((low,high,shift),coeff)]
            noise=rng.standard_normal(2*len(points))
            order=rng.permutation(len(points))
            for budget in budgets:
                obs,test=scalar_indices(order[:budget]),scalar_indices(order[budget:])
                k=kernels(geo,obs,test)
                for scenario,(a,b,sigma) in SCENARIOS.items():
                    truth=fields[0]+a*fields[1]+b*fields[2]
                    y=truth[obs]+sigma*noise[obs]
                    common=dict(rep=rep,trial=t,budget=budget,scenario=scenario)
                    oracle=two_band(low,high,shift,a,b)
                    for name,basis,resid in [('truncated',low,0.),('frozen',learned,0.),
                                            ('white',low,white),('oracle',oracle,0.)]:
                        m,v,d,_=posterior(*basis,obs,test,y,sigma,resid)
                        score=metrics(truth[test],m,v,None)
                        score.pop('divergence_rms')
                        records.append(dict(**common,model=name,**score))
                    tic=time.perf_counter()
                    # Reuse known-noise slice from full bank at largest budget.
                    unknown=budget==max(budgets)
                    bank=component_bank(k,y,NOISE_GRID if unknown else (sigma,))
                    elapsed=time.perf_counter()-tic
                    m,v,loge,states,noises=bank
                    select=noises==sigma
                    for name,prior,mask in [('weak',hyperprior(),select),
                                            ('informed',hyperprior(fit),select),
                                            ('unknown_noise',hyperprior(fit),np.ones(len(states),bool))]:
                        if name=='unknown_noise' and not unknown:
                            continue
                        tic=time.perf_counter()
                        w=weights(loge[mask],prior,states[mask])
                        score=mixture_metrics(truth[test],m[mask],v[mask],w)
                        records.append(dict(**common,model=name,**score))
                        diag.append(dict(**common,model=name,**diagnostics(w,states[mask],noises[mask]),
                                         bank_seconds=elapsed,score_seconds=time.perf_counter()-tic))
    # Resample fields within each training replicate. Conditional on these fits;
    # two replicates cannot quantify population training-set uncertainty.
    rng=np.random.default_rng(streams[-1])
    idx=np.concatenate([i*trials+rng.integers(0,trials,(2000,trials)) for i in range(repeats)],axis=1)
    summary,paired,post=[],[],[]
    keys=('rmse','nlpd','width90','coverage50','coverage80','coverage90','coverage95')
    for scenario in SCENARIOS:
        for budget in budgets:
            models=['truncated','frozen','white','oracle','weak','informed']+(['unknown_noise'] if budget==max(budgets) else [])
            groups={name:[r for r in records if r['scenario']==scenario and r['budget']==budget and r['model']==name]
                    for name in models}
            for name,rows in groups.items():
                entry=dict(scenario=scenario,budget=budget,model=name)
                for key in keys:
                    arr=np.array([r[key] for r in rows])
                    entry[key]=float(arr.mean())
                    entry[key+'_ci95']=np.quantile(arr[idx].mean(1),[.025,.975]).tolist()
                summary.append(entry)
                if name in ('weak','informed','unknown_noise'):
                    d=[r for r in diag if r['scenario']==scenario and r['budget']==budget and r['model']==name]
                    post.append(dict(scenario=scenario,budget=budget,model=name,
                                     **{k:float(np.mean([r[k] for r in d])) for k in ('absent','A','B','mixed','strong_mass','amplitude_mean','noise_mean','entropy','bank_seconds','score_seconds')}))
            for name in ('weak','informed','unknown_noise'):
                if name not in groups: continue
                for ref in ('frozen','white','oracle'):
                    for key in ('rmse','nlpd','coverage90'):
                        arr=np.array([a[key]-b[key] for a,b in zip(groups[name],groups[ref])])
                        paired.append(dict(scenario=scenario,budget=budget,model=name,reference=ref,metric=key,
                                           difference=float(arr.mean()),ci95=np.quantile(arr[idx].mean(1),[.025,.975]).tolist()))
    return dict(config=dict(ntrain=ntrain,trials=trials,repeats=repeats,seed=seed,budgets=list(budgets),
                            states=STATES,noise_grid=NOISE_GRID,python=platform.python_version(),
                            numpy=np.__version__,scipy=scipy.__version__,elapsed_seconds=time.perf_counter()-start),
                fits=fit_records,summary=summary,paired=paired,posterior=post,records=records,diagnostics=diag)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train',type=int,default=48)
    p.add_argument('--trials',type=int,default=40)
    p.add_argument('--repeats',type=int,default=2)
    p.add_argument('--seed',type=int,default=20261213)
    p.add_argument('--output',type=Path,default=Path('results/hierarchical.json'))
    a=p.parse_args()
    result=run(a.train,a.trials,a.repeats,a.seed)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,allow_nan=False)+'\n',encoding='utf-8')
    print('CONFIG',json.dumps(result['config']))
    print('FITS',json.dumps(result['fits']))
    for r in result['summary']:
        if r['budget']==32:
            print('RESULT',json.dumps({k:r[k] for k in ('scenario','budget','model','rmse','nlpd','coverage90','width90')}))
    for r in result['posterior']:
        if r['budget']==32: print('POST',json.dumps(r))
    for r in result['paired']:
        if r['budget']==32 and r['model']=='informed' and r['metric'] in ('rmse','nlpd') and r['reference'] in ('frozen','white'): print('PAIR',json.dumps(r))


if __name__=='__main__':
    main()
