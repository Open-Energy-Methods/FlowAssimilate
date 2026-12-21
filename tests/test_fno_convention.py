import numpy as np
from flowassimilate.fno_convention import model,ConfiguredState,hash_manifest,SCREEN,CONFIRM
from flowassimilate.fno_external import TRAIN,VALIDATION,TEST

def test_configuration_propagation():
    c=dict(dt=.75,nu=.001,sign=1.,force=.1)
    state=ConfiguredState(c)
    x=np.zeros(state.ncoef)
    w,_=state.solver.advance(state.unpack(x),.75,.025)
    np.testing.assert_allclose(state.evolve(x),state.pack(w),atol=1e-14)
    assert state.solver.divergence_rms(w)<1e-12

def test_split_and_manifest():
    assert set(SCREEN).isdisjoint(CONFIRM)
    assert set(SCREEN+CONFIRM)<=set(TRAIN)
    assert len(set(TRAIN+VALIDATION+TEST))==len(TRAIN+VALIDATION+TEST)
    assert hash_manifest({"a":1,"b":2})==hash_manifest({"b":2,"a":1})
