"""Independent small-mode Fourier Galerkin reference for periodic 2D vorticity.
No production FFT, nonlinear operator or time stepping is used.
"""
import numpy as np
from scipy.integrate import solve_ivp


class GalerkinReference:
    def __init__(self, cutoff, nu):
        if not isinstance(cutoff,int) or cutoff<1 or not np.isfinite(nu) or nu<0:
            raise ValueError("invalid cutoff or viscosity")
        self.modes=np.array([(i,j) for i in range(-cutoff,cutoff+1)
                             for j in range(-cutoff,cutoff+1) if i or j])
        self.k2=np.sum(self.modes**2,axis=1)
        self.nu=nu
        index={tuple(k):i for i,k in enumerate(self.modes)}
        a=[];b=[];c=[];factor=[]
        for i,p in enumerate(self.modes):
            for j,q in enumerate(self.modes):
                k=index.get(tuple(p+q))
                if k is not None:
                    a.append(i);b.append(j);c.append(k)
                    factor.append((p[1]*q[0]-p[0]*q[1])/self.k2[i])
        self.a=np.array(a);self.b=np.array(b);self.c=np.array(c)
        self.factor=np.array(factor)

    def nonlinear(self,w):
        w=np.asarray(w,complex)
        if w.shape!=self.k2.shape: raise ValueError("invalid state")
        terms=self.factor*w[self.a]*w[self.b]
        return (np.bincount(self.c,weights=terms.real,minlength=len(w))
                +1j*np.bincount(self.c,weights=terms.imag,minlength=len(w)))

    def rhs(self,t,w,forcing=None):
        out=self.nonlinear(w)-self.nu*self.k2*w
        if forcing is not None: out+=forcing(t)
        return out

    def advance(self,w,duration,forcing=None,rtol=1e-11,atol=1e-13):
        sol=solve_ivp(lambda t,y:self.rhs(t,y,forcing),(0,duration),w,
                      method="DOP853",rtol=rtol,atol=atol)
        if not sol.success: raise RuntimeError(sol.message)
        return sol.y[:,-1]

    def invariants(self,w):
        p=abs(w)**2
        return np.array([.5*np.sum(p/self.k2),.5*np.sum(p),.5*np.sum(p*self.k2)])
