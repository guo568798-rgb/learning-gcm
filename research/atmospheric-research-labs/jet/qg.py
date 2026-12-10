"""Equal-layer two-layer quasi-geostrophic model. Python >=3.10 + NumPy.

All solver variables are dimensionless (Ld, Uref and Ld/Uref).
Arrays of Fourier coefficients are ordered [layer, ky, kx], full complex
forward-normalized FFT. The imposed background winds are constant.
"""
from dataclasses import dataclass
from math import pi, sqrt
import numpy as np


@dataclass(frozen=True)
class Params:
    ld: float = 700_000.0
    uref: float = 10.0
    beta_si: float = 1.6e-11
    shear_si: float = 24.0
    mean_si: float = 15.0

    @property
    def b(self): return self.beta_si * self.ld ** 2 / self.uref
    @property
    def s(self): return self.shear_si / self.uref
    @property
    def u(self): return self.mean_si/self.uref + np.array([.5, -.5])*self.s
    @property
    def grad(self): return self.b + np.array([.5, -.5])*self.s
    @property
    def days(self): return self.ld/self.uref/86400


def pvmat(k,l):
    a = k*k+l*l
    return np.array([[-a-.5,.5],[.5,-a-.5]])


def phase_modes(k,l,p):
    """Return both phase speeds and associated PV eigenvectors."""
    inv = np.linalg.inv(pvmat(k,l))
    C = np.diag(p.u) + np.diag(p.grad) @ inv
    return np.linalg.eig(C)


def closed(k,l,p):
    """Phase speed center, signed discriminant, and growth for k>0."""
    a = np.asarray(k)**2 + np.asarray(l)**2
    m = p.mean_si/p.uref - p.b*(a+.5)/(a*(a+1))
    D = (.5*p.b/(a*(a+1)))**2 + .25*p.s**2*(a-1)/(a+1)
    return m,D,np.abs(k)*np.sqrt(np.maximum(0,-D))


def window(p):
    """Neutral wavenumbers for l=0 in k*Ld. None if no growing interval."""
    if abs(p.s) <= 2*abs(p.b): return None
    t = sqrt(max(0,1-(2*p.b/p.s)**2))
    return ((.5*(1-t))**.25, (.5*(1+t))**.25)


def fastest(p):
    band = window(p)
    if band is None: return None
    lo,hi=band
    # Golden-section search of the positive growth lobe.
    ratio=(sqrt(5)-1)/2
    for _ in range(88):
        x=hi-ratio*(hi-lo); y=lo+ratio*(hi-lo)
        if closed(x,0,p)[2] < closed(y,0,p)[2]: lo=x
        else: hi=y
    return (lo+hi)*.5


class Box:
    def __init__(self,nx=72,ny=36, lx_km=24000.,ly_km=12000.,p=None):
        self.p=p or Params(); self.nx,self.ny=nx,ny
        self.lx, self.ly = lx_km*1000/self.p.ld, ly_km*1000/self.p.ld
        ix=np.rint(np.fft.fftfreq(nx)*nx).astype(int)
        iy=np.rint(np.fft.fftfreq(ny)*ny).astype(int)
        self.mx,self.my=np.meshgrid(ix,iy)
        self.kx=2*pi*self.mx/self.lx; self.ky=2*pi*self.my/self.ly
        self.a=self.kx**2+self.ky**2
        self.inv_a=np.divide(1.,self.a,out=np.zeros_like(self.a),where=self.a>0)
        self.mask=(3*np.abs(self.mx)<nx)&(3*np.abs(self.my)<ny)
        self.high=(np.abs(self.mx)>=nx/4)|(np.abs(self.my)>=ny/4)
        self.u=self.p.u[:,None,None]; self.g=self.p.grad[:,None,None]

    def invert(self,q):
        plus=-.5*(q[0]+q[1])*self.inv_a
        minus=-.5*(q[0]-q[1])/(self.a+1)
        return np.array([plus+minus,plus-minus])

    def to_pv(self,psi):
        return -self.a*psi+.5*(psi[::-1]-psi)

    def rhs(self,q,nonlinear=True):
        psi=self.invert(q)
        linear=-1j*self.kx*(self.u*q+self.g*psi)
        if not nonlinear: return linear
        # Transform four derivative fields together; truncate products using
        # the strict two-thirds Galerkin rule. The four fields are real.
        hats=1j*np.stack((self.kx*psi,self.ky*psi,self.kx*q,self.ky*q))
        px,py,qx,qy=np.fft.ifft2(hats,axes=(-2,-1),norm="forward").real
        jac=np.fft.fft2(px*qy-py*qx,axes=(-2,-1),norm="forward")
        jac[:,0,0]=0
        return linear-self.mask*jac

    def step(self,q,dt,nonlinear=True):
        f=lambda x:self.rhs(x,nonlinear)
        f1=f(q);f2=f(q+dt*.5*f1);f3=f(q+dt*.5*f2);f4=f(q+dt*f3)
        return q+dt/6*(f1+2*f2+2*f3+f4)

    def eddy_energy(self,q):
        return -.5*np.vdot(self.invert(q),q).real

    def diagnostics(self,q,nl=True):
        psi=self.invert(q)
        parts=-.5*(psi.conj()*q).real.sum(axis=0)
        E=float(parts.sum())
        # Actual semidiscrete energy tendency compared with independent
        # analytic conversion from the maintained background shear.
        rate=-np.vdot(psi,self.rhs(q,nl)).real
        convert=-.5*self.p.s*np.vdot(1j*self.kx*psi[0],psi[1]).real
        ke=.5*np.sum(self.a*np.sum(abs(psi)**2,axis=0))
        ape=.25*np.sum(abs(psi[0]-psi[1])**2)
        # KE + APE is positive definite even if the per-layer contributions
        # to -<psi*q>/2 need not be positive.
        return dict(energy=float(E),ke=float(ke),ape=float(ape),
                    conversion=float(convert),rhs_dE_dt=float(rate),
                    budget_residual=float(rate-convert),
                    upper_quarter_energy_fraction=float(parts[self.high].sum()/E))

    def initial(self,modes,velocity_rms=0.7,seed=2026):
        """Seed hermitian conjugate pairs with fixed phases shared by grids.
        velocity_rms is m/s across the two equal layers combined by averaging.
        """
        q=np.zeros((2,self.ny,self.nx),complex)
        rng=np.random.default_rng(seed)
        for m,n in modes:
            ix,iy=m%self.nx,n%self.ny
            c,v=phase_modes(self.kx[iy,ix],self.ky[iy,ix],self.p)
            # Select growing member; for two neutral branches use eastmost.
            j=np.argmax(c.imag) if max(c.imag)>1e-10 else np.argmax(c.real)
            z=v[:,j].astype(complex)
            z*=np.exp(-1j*np.angle(z[np.argmax(abs(z))])) # reproducible phase
            psi=self.invert_mode(z,self.kx[iy,ix],self.ky[iy,ix])
            z/=np.sqrt(self.a[iy,ix]*np.sum(abs(psi)**2))
            z*=np.exp(2j*pi*rng.uniform())
            q[:,iy,ix]=z;q[:,-n%self.ny,-m%self.nx]=z.conj()
        psi=self.invert(q)
        speed=np.sqrt(.5*np.sum(self.a*abs(psi)**2))*self.p.uref
        return q*velocity_rms/speed

    @staticmethod
    def invert_mode(q,k,l):
        return np.linalg.solve(pvmat(k,l),q)


def linear_exact(box,q,t):
    """Exact linear evolution of each initially occupied Fourier coefficient."""
    out=np.zeros_like(q)
    for iy,ix in np.argwhere(np.max(abs(q),axis=0)>1e-14):
        k,l=box.kx[iy,ix],box.ky[iy,ix]
        c,V=phase_modes(k,l,box.p)
        out[:,iy,ix]=V@(np.exp(-1j*k*c*t)*np.linalg.solve(V,q[:,iy,ix]))
    return out
