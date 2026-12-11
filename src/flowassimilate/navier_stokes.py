"""Dealiased periodic 2D incompressible Navier–Stokes in vorticity form.

Dimensionless domain [0,2*pi)^2, zero mean velocity and vorticity.
Normalized complex Fourier coefficients; last two axes are x,y.
No forcing, no subgrid closure. Classical explicit RK4.
"""
import numpy as np


class PeriodicNS:
    def __init__(self, n, nu):
        if not isinstance(n, (int, np.integer)) or n < 12 or n % 2:
            raise ValueError("even grid size >= 12 required")
        if not np.isfinite(nu) or nu < 0:
            raise ValueError("finite nonnegative viscosity required")
        self.n, self.nu = n, float(nu)
        self.x = 2*np.pi*np.arange(n)/n
        self.k = np.rint(np.fft.fftfreq(n)*n).astype(int)
        self.kx,self.ky = np.meshgrid(self.k,self.k,indexing="ij")
        self.k2 = self.kx**2+self.ky**2
        # Strict cutoff avoids the equality alias at N/3.
        self.mask = (3*abs(self.kx)<n)&(3*abs(self.ky)<n)
        self.mask[0,0] = False
        self.inv_k2 = np.divide(1., self.k2, out=np.zeros_like(self.k2,dtype=float), where=self.k2!=0)
        self.max_k2 = np.max(self.k2[self.mask])

    def fft(self, a):
        return np.fft.fft2(a,axes=(-2,-1),norm="forward")

    def ifft(self, a):
        return np.fft.ifft2(a,axes=(-2,-1),norm="forward").real

    def project(self, a):
        return np.asarray(a)*self.mask

    def velocity_hat(self, w):
        psi = w*self.inv_k2
        return 1j*self.ky*psi,-1j*self.kx*psi

    def velocity(self, w):
        u,v=self.velocity_hat(w)
        return self.ifft(u),self.ifft(v)

    def nonlinear(self, w):
        w=self.project(w)
        u,v=self.velocity(w)
        wx=self.ifft(1j*self.kx*w)
        wy=self.ifft(1j*self.ky*w)
        return self.project(-self.fft(u*wx+v*wy))

    def rhs(self, w):
        w=self.project(w)
        return self.nonlinear(w)-self.nu*self.k2*w

    def step(self, w, dt):
        if not np.isfinite(dt) or dt<=0:
            raise ValueError("positive finite time step required")
        w=self.project(w)
        k1=self.rhs(w)
        k2=self.rhs(w+.5*dt*k1)
        k3=self.rhs(w+.5*dt*k2)
        k4=self.rhs(w+dt*k3)
        return self.project(w+dt*(k1+2*k2+2*k3+k4)/6)

    def stable_dt(self,w,cap):
        """Conservative explicit step bound; also limits viscous eigenvalues."""
        u,v=self.velocity(w)
        speed=np.max(abs(u)+abs(v))
        adv=np.inf if speed==0 else .4*(2*np.pi/self.n)/speed
        diff=np.inf if self.nu==0 else .4/(self.nu*self.max_k2)
        return min(cap,adv,diff)

    def advance(self,w,duration,dt_cap,*,adaptive=True):
        if not np.isfinite(duration) or duration<0 or not np.isfinite(dt_cap) or dt_cap<=0:
            raise ValueError("invalid time interval or step cap")
        t=0.;steps=0;min_dt=np.inf;max_dt=0.
        w=self.project(w)
        while duration-t>1e-13*max(1.,duration):
            bound=self.stable_dt(w,dt_cap) if adaptive else dt_cap
            dt=min(bound,duration-t)
            w=self.step(w,dt)
            if not np.isfinite(w).all():
                raise FloatingPointError("nonfinite Navier–Stokes state")
            t+=dt;steps+=1;min_dt=min(min_dt,dt);max_dt=max(max_dt,dt)
        return w,dict(steps=steps,min_dt=float(min_dt if steps else 0.),max_dt=float(max_dt))

    def invariants(self,w):
        """Spatially averaged kinetic energy, enstrophy, palinstrophy."""
        w=self.project(w)
        power=abs(w)**2
        return tuple(float(x) for x in (.5*np.sum(power*self.inv_k2),.5*np.sum(power),.5*np.sum(power*self.k2)))

    def divergence_rms(self,w):
        u,v=self.velocity_hat(w)
        return float(np.sqrt(np.sum(abs(1j*self.kx*u+1j*self.ky*v)**2)))

    def transfer(self,w):
        """Instantaneous nonlinear contributions to E and Z (should vanish)."""
        w=self.project(w);r=self.nonlinear(w)
        return float(np.vdot(w*self.inv_k2,r).real),float(np.vdot(w,r).real)


def transfer_grid(w,src,dst):
    """Spectral Galerkin transfer, never physical downsampling/aliasing.

    Normalized FFT coefficients mean no grid-size amplitude correction.
    """
    if np.shape(w)[-2:]!=(src.n,src.n):
        raise ValueError("source shape does not match grid")
    out=np.zeros(np.shape(w)[:-2]+(dst.n,dst.n),complex)
    k=src.k[(3*abs(src.k)<src.n)&(3*abs(src.k)<dst.n)]
    si=k%src.n;di=k%dst.n
    out[...,di[:,None],di[None,:]]=w[...,si[:,None],si[None,:]]
    return dst.project(out)


def taylor_green(solver,t=0.,amplitude=1.,mode=1):
    """u=A sin(mx) cos(my), v=-A cos(mx) sin(my), omega=2m A sin(mx)sin(my)."""
    if mode<1 or 3*mode>=solver.n:
        raise ValueError("Taylor–Green mode outside retained spectrum")
    x,y=np.meshgrid(solver.x,solver.x,indexing="ij")
    a=amplitude*np.exp(-2*solver.nu*mode**2*t)
    return solver.project(solver.fft(2*mode*a*np.sin(mode*x)*np.sin(mode*y)))


def initial_state(solver,seed,high_rms=.30):
    """Common continuous Fourier initial condition, random phases.

    Low band max norm 1–4 with velocity RMS 1; high band 8–11 with
    velocity RMS high_rms. Each independent shell normalized before projection.
    Construct on grid >= 36, then use transfer_grid for coarser solvers.
    """
    if solver.n<36 or high_rms<0:
        raise ValueError("initial reference grid >=36 and nonnegative high RMS")
    rng=np.random.default_rng(seed)
    norm=np.maximum(abs(solver.kx),abs(solver.ky))
    result=np.zeros((solver.n,solver.n),complex)
    for lo,hi,target in ((1,4,1.),(8,11,high_rms)):
        # Draw the same continuous coefficients independent of grid size.
        # Generate the real-field conjugate pairs directly.
        w=np.zeros_like(result)
        for i in range(hi+1):
            for j in range(-hi,hi+1):
                if (i==0 and j<=0) or not lo<=max(abs(i),abs(j))<=hi: continue
                z=(rng.normal()+1j*rng.normal())/(i*i+j*j)**.25
                w[i%solver.n,j%solver.n]=z
                w[-i%solver.n,-j%solver.n]=z.conjugate()
        e=solver.invariants(w)[0]
        if target>0: result+=w*target/np.sqrt(2*e)
    return solver.project(result)
