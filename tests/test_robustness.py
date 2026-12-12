import numpy as np
from flowassimilate.robustness import (schedule,select,VAL,TEST,TRAIN,FastState,PHYSICS,
    calibrated_scores,evaluate,observation_setup,FRAMES)
from flowassimilate.hybrid import simplex


def test_schedules_and_splits():
    assert len(set(TRAIN+VAL+TEST))==len(TRAIN+VAL+TEST)
    assert [t for t in range(FRAMES) if not schedule("outage",t)[0]]==list(range(12,17))
    assert schedule("known_noise",8)==(True,2.,2.)
    assert schedule("unknown_noise",8)==(True,2.,1.)


def test_select_guardrail():
    a=dict(index=0,eligible=False,mean_nlpd=-2.)
    b=dict(index=1,eligible=True,mean_nlpd=-1.)
    assert select([a,b])==(b,True)
    assert select([a])==(a,False)


def test_multilevel_coverage_and_pit():
    s=FastState(PHYSICS);d=s.ncoef;h=s.H.shape[0]
    x=np.zeros(d);v=np.ones(h)
    r=calibrated_scores(s,x,v,x,np.zeros(h),np.zeros(h),np.arange(h))
    assert all(r[f"full_coverage{l}"]==1 for l in (50,80,90,95))
    assert sum(r["full_pit"])==h


def test_outage_no_fictitious_analysis_and_budgets():
    s=FastState(PHYSICS);d=s.ncoef;h=s.H.shape[0]
    x=np.zeros((FRAMES,d));f=np.zeros((FRAMES,h))
    fit=dict(mean=x,var=np.ones_like(x)*1e-4,q=np.zeros((FRAMES-1,d)),
             bias=np.zeros((FRAMES-1,d)),residual=np.zeros((2,FRAMES,h)),
             resmean=f,sigma=.1,scale=1.)
    setup=observation_setup(s,fit,f,123,8)
    # Cheap snapshot verifies no fabricated observation updates.
    rows=evaluate(s,fit,x,f,123,8,[],"outage","snapshot",(0.,0.,1.),setup)
    assert len(rows)==15
    assert {r["step"] for r in rows}.isdisjoint(range(12,17))
    assert all(r["scalar_measurements"]==16 and r["lead"]==0 for r in rows)
    # Test recursive bookkeeping cheaply using zero-duration propagation.
    s.evolve=lambda a:a.copy()
    z=[simplex(d,4)]*(FRAMES-1)
    rows=evaluate(s,fit,x,f,123,8,z,"outage","frozen",(.025,1.,1.),setup)
    assert len(rows)==34
    assert not any(r["phase"]=="analysis" and 12<=r["step"]<=16 for r in rows)
    a=next(r for r in rows if r["step"]==17 and r["phase"]=="forecast")
    b=next(r for r in rows if r["step"]==17 and r["phase"]=="analysis")
    assert a["lead"]==6 and a["scalar_measurements"]==192
    assert b["lead"]==0 and b["scalar_measurements"]==208
