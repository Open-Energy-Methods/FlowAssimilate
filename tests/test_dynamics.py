import numpy as np
from flowassimilate.navier_stokes import PeriodicNS,taylor_green,transfer_grid,initial_state
from flowassimilate.dynamics_study import verify,trajectory,velocity_error


def test_taylor_green_fourth_order_and_budgets():
    v=verify()
    assert min(min(x["orders"]) for x in v["temporal_orders"])>3.8


def test_spectral_transfer_and_curl():
    a,b=PeriodicNS(48,.01),PeriodicNS(24,.01)
    w=taylor_green(a,mode=3)
    small=transfer_grid(w,a,b)
    np.testing.assert_allclose(small,taylor_green(b,mode=3),atol=1e-13)
    np.testing.assert_allclose(transfer_grid(small,b,a),w,atol=1e-13)
    u,v=b.velocity(small)
    x,y=np.meshgrid(b.x,b.x,indexing="ij")
    np.testing.assert_allclose(u,np.sin(3*x)*np.cos(3*y),atol=1e-13)
    np.testing.assert_allclose(v,-np.cos(3*x)*np.sin(3*y),atol=1e-13)


def test_dealias_against_direct_convolution():
    # Small real Fourier field with edge modes; compare exact nonwrapped sum.
    s=PeriodicNS(12,0.)
    w=np.zeros((12,12),complex)
    for i,j,z in ((3,2,1+2j),(2,-3,.4-.7j),(1,1,-.5+.2j)):
        w[i%12,j%12]=z;w[-i%12,-j%12]=z.conjugate()
    u,v=s.velocity_hat(w)
    active=[(i,j) for i in range(-3,4) for j in range(-3,4) if w[i%12,j%12]!=0]
    exact=np.zeros_like(w)
    for i,j in active:
        for p,q in active:
            if abs(i+p)>=4 or abs(j+q)>=4 or (i+p==0 and j+q==0):continue
            exact[(i+p)%12,(j+q)%12]-=(u[i%12,j%12]*1j*p+v[i%12,j%12]*1j*q)*w[p%12,q%12]
    np.testing.assert_allclose(s.nonlinear(w),exact,atol=2e-14)
    assert np.linalg.norm(exact)>0


def test_initial_conditions_and_grid_independence():
    a,b,c=PeriodicNS(48,.01),PeriodicNS(96,.01),PeriodicNS(24,.01)
    w=initial_state(a,42);z=initial_state(b,42)
    np.testing.assert_allclose(w,transfer_grid(z,b,a),atol=2e-14)
    np.testing.assert_allclose(2*a.invariants(w)[0],1.09)
    np.testing.assert_allclose(2*c.invariants(transfer_grid(w,a,c))[0],1.)
    assert np.max(abs(a.nonlinear(w)))>0


def test_viscous_decay_and_time_alignment():
    s=PeriodicNS(48,.01);w=initial_state(s,42)
    states,info=trajectory(s,w,[0.,.05,.1],.01)
    for a,b in zip(states[:-1],states[1:]):
        e,z,_=s.invariants(a);f,g,_=s.invariants(b)
        assert f<e and g<z
        assert s.divergence_rms(b)<1e-12
    assert info["steps"]>=10
    assert velocity_error(s,states[-1],w)>0
