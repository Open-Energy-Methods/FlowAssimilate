"""Plots for the finite-mixture discrepancy study."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def plot(r,out):
    out.mkdir(parents=True,exist_ok=True)
    rows=r['summary'];post=r['posterior'];n=max(r['config']['budgets'])
    scenarios=list(dict.fromkeys(x['scenario'] for x in rows))
    models=['truncated','frozen','white','weak','informed','unknown_noise','oracle']
    lookup={(x['scenario'],x['budget'],x['model']):x for x in rows}
    fig,ax=plt.subplots(1,3,figsize=(17,6),layout='constrained')
    for a,key,title in zip(ax,['rmse','coverage90','nlpd'],['Held-out RMSE','90% coverage','Marginal NLPD']):
        arr=np.array([[lookup[s,n,m][key] for m in models] for s in scenarios])
        im=a.imshow(arr,aspect='auto',cmap='viridis')
        for i,j in np.ndindex(arr.shape):
            a.text(j,i,f'{arr[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if im.norm(arr[i,j])<.55 else 'black')
        a.set_xticks(range(len(models)),models,rotation=50,ha='right')
        a.set_yticks(range(len(scenarios)),scenarios);a.set_title(title);fig.colorbar(im,ax=a,shrink=.7)
    fig.savefig(out/'stress_tests.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    for a,s in zip(ax.flat,['nominal','absent','strong','shifted','mixed_off_grid','low_noise']):
        for m in ['frozen','white','weak','informed','oracle']:
            vals=[lookup[s,b,m] for b in r['config']['budgets']]
            a.plot(r['config']['budgets'],[v['coverage90'] for v in vals],'o-',label=m)
        a.axhline(.9,ls=':',color='black');a.set(ylim=(0,1.03),title=s,xlabel='Sensors',ylabel='Coverage')
    ax.flat[0].legend(fontsize=8);fig.savefig(out/'sensor_calibration.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for a,m in zip(ax,['weak','informed']):
        d=[next(x for x in post if x['scenario']==s and x['budget']==n and x['model']==m) for s in scenarios]
        base=np.zeros(len(d))
        for band in ['absent','A','B','mixed']:
            v=np.array([x[band] for x in d]);a.bar(scenarios,v,bottom=base,label=band);base+=v
        a.tick_params(axis='x',rotation=40);a.set(title=m,ylabel='Mean posterior mass',ylim=(0,1))
    ax[0].legend();fig.savefig(out/'band_identification.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for a,s in zip(ax,['nominal','shifted']):
        for m in models:
            x=lookup[s,n,m];a.plot([.5,.8,.9,.95],[x['coverage'+str(k)] for k in (50,80,90,95)],'o-',label=m)
        a.plot([.45,1],[.45,1],'k:');a.set(title=s,xlim=(.45,1),ylim=(0,1),xlabel='Nominal',ylabel='Observed')
    ax[0].legend(fontsize=8);fig.savefig(out/'mixture_calibration.png',dpi=180);plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    plot(json.loads(a.input.read_text()),a.out)
