import numpy as np
from flowassimilate.channel_flow import ChannelFlow


def test_poiseuille_convergence():
    errors=[]
    for n in (16,32,64,128):
        f=ChannelFlow(8,n,2.,1.,.1,.2)
        errors.append(np.max(abs(f.steady()-f.analytical_steady())))
    np.testing.assert_allclose(np.log2(np.array(errors[:-1])/errors[1:]),2.,atol=1e-6)


def test_transient():
    f=ChannelFlow(8,32,2.,1.,.1,.2)
    a=f.steady()+f.modes[:,3]
    target=f.steady()+np.exp(f.eigenvalues[3]*.4)*f.modes[:,3]
    np.testing.assert_allclose(f.advance(a,.4),target,atol=1e-12)
    np.testing.assert_allclose(f.advance(a,0),a,atol=1e-12)


def test_face_continuity():
    f=ChannelFlow(8,32,2.,1.,.1,.2)
    u,v=f.faces(f.steady())
    assert u.shape==(8,32) and v.shape==(8,33)
    np.testing.assert_allclose((u-np.roll(u,1,axis=0))/f.dx+np.diff(v,axis=1)/f.dy,0.)


def test_sparse_reconstruction():
    f=ChannelFlow(8,16,2.,1.,.1,.2)
    m=np.zeros(16);P=np.eye(16);idx=np.array([2,8,13]);y=np.array([1.,2.,1.])
    a,C,_=f.reconstruct(m,P,idx,y,.1*np.eye(3))
    np.testing.assert_allclose(a[idx],y/1.1)
    np.testing.assert_allclose(np.diag(C)[idx],.1/1.1)
