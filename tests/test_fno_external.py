import numpy as np
from flowassimilate.fno_external import ForcedNS,ExternalState,fields,qualify,TRAIN,VALIDATION,TEST,NU
from flowassimilate.navier_stokes import taylor_green


def test_forced_exact_single_eigenshell():
    s=ForcedNS(32)
    w=np.zeros((32,32),complex)
    t=.4
    a,_=s.advance(w,t,.005)
    exact=s.force*(1-np.exp(-2*s.nu*t))/(2*s.nu)
    np.testing.assert_allclose(a,exact,atol=1e-12)
    assert s.divergence_rms(a)<1e-12


def test_external_field_conversion_and_split():
    s=ForcedNS(64);c=ExternalState(ForcedNS(16))
    w=taylor_green(s,mode=2)
    raw=s.ifft(w)[None]
    x,f=fields(raw,c)
    np.testing.assert_allclose(x@c.H.T,f,atol=1e-13)
    assert len(set(TRAIN+VALIDATION+TEST))==len(TRAIN+VALIDATION+TEST)
    np.testing.assert_allclose(NU,.001*(2*np.pi)**2)


def test_qualification_rejects_wrong_dynamics():
    rng=np.random.default_rng(42)
    raw=rng.normal(size=(4,2,64,64))
    assert not qualify(raw)["gate"]["passed"]
