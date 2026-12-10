"""Linear equatorial beta-plane shallow water; Fourier x, orthonormal Hermite y."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Params:
    nx:int=192
    modes:int=12
    length:float=48.
    r:float=.14
    eps:float=.14
    sx:float=2.5
    sy:float=1.
    y0:float=0.
    strength:float=1.
    beta_factor:float=1.

def basis(n,y):
    """Normalized physicists' Hermite functions."""
    y=np.asarray(y,dtype=float)
    b=np.empty((n,len(y)));b[0]=np.pi**(-.25)*np.exp(-y*y/2)
    if n>1:b[1]=np.sqrt(2)*y*b[0]
    for j in range(1,n-1):b[j+1]=np.sqrt(2/(j+1))*y*b[j]-np.sqrt(j/(j+1))*b[j-1]
    return b
def hermite_operators(n):
    upper=np.diag(np.sqrt(np.arange(1,n)/2),1)
    return upper+upper.T,upper-upper.T
def inviscid(k,n,beta_factor=1.):
    Y,D=hermite_operators(n);Y=Y*beta_factor;z=np.zeros((n,n));X=1j*k*np.eye(n)
    return np.block([[z,Y,-X],[-Y,z,-D],[-X,-D,z]])
def coordinates(p):
    return (np.arange(p.nx)-p.nx//2)*p.length/p.nx
def source(p):
    """Mass sink normalized to integral -strength before meridional truncation."""
    x=coordinates(p);dx=p.length/p.nx
    yq=np.linspace(-14,14,1121);dy=yq[1]-yq[0]
    gy=np.exp(-.5*((yq-p.y0)/p.sy)**2)/(np.sqrt(2*np.pi)*p.sy)
    yc=basis(p.modes,yq)@gy*dy
    # Explicitly sum nearest periodic images, sufficient for all declared width/domain pairs.
    gx=sum(np.exp(-.5*((x+j*p.length)/p.sx)**2) for j in (-1,0,1))
    gx/=gx.sum()*dx
    F=np.zeros((p.nx,3,p.modes))
    F[:,2,:]=-p.strength*gx[:,None]*yc
    return F
def steady(p):
    if min(p.r,p.eps)<=0:raise ValueError("A unique damped steady solution requires positive r and eps here.")
    F=source(p); f=np.fft.rfft(F,axis=0)
    kv=2*np.pi*np.fft.rfftfreq(p.nx,p.length/p.nx)
    damp=np.diag(np.repeat([p.r,p.r,p.eps],p.modes))
    z=np.empty_like(f);res=[]
    for i,k in enumerate(kv):
        # For an even real grid set the unresolved signed Nyquist first derivative to zero.
        if p.nx%2==0 and i==len(kv)-1:k=0.
        op=damp-inviscid(k,p.modes,p.beta_factor)
        z[i]=np.linalg.solve(op,f[i].ravel()).reshape(3,p.modes)
        res.append(np.linalg.norm(op@z[i].ravel()-f[i].ravel())**2)
    state=np.fft.irfft(z,n=p.nx,axis=0)
    residual=float(np.sqrt(sum(res))/np.linalg.norm(f)) if np.any(f) else 0.
    return state,F,residual

def field(state,y):
    """[x,component,mode] -> [component,y,x]."""
    return np.einsum("xcn,ny->cyx",state,basis(state.shape[-1],y))

def block(k,n=1):
    """p_(n+1), v_n, m_(n-1), with p,m=(h +/- u)/sqrt(2)."""
    a=np.sqrt(n+1);b=np.sqrt(n)
    return np.array([[-1j*k,a,0],[-a,0,b],[0,-b,1j*k]],dtype=complex)

def project_modes(state,p):
    """Orthogonal projection onto the Kelvin and lowest symmetric Rossby branch."""
    if p.beta_factor!=1:raise ValueError("This basis projection assumes the reference positive equatorial beta")
    z=np.fft.rfft(state,axis=0);K=np.zeros_like(z);R=np.zeros_like(z)
    c=1/np.sqrt(2);ps=(z[:,2]+z[:,0])*c;ms=(z[:,2]-z[:,0])*c
    K[:,0,0]=ps[:,0]*c;K[:,2,0]=ps[:,0]*c
    kv=2*np.pi*np.fft.rfftfreq(p.nx,p.length/p.nx)
    for i,k in enumerate(kv):
        if p.nx%2==0 and i==len(kv)-1:k=0.
        vec=np.linalg.eigh(1j*block(k))[1][:,1] # middle frequency branch
        a=vec*np.vdot(vec,[ps[i,2],z[i,1,1],ms[i,0]])
        R[i,0,2]=a[0]*c;R[i,2,2]=a[0]*c
        R[i,1,1]=a[1]
        R[i,0,0]=-a[2]*c;R[i,2,0]=a[2]*c
    return np.fft.irfft(K,n=p.nx,axis=0),np.fft.irfft(R,n=p.nx,axis=0)

def energy(state,dx):return .5*dx*float(np.sum(state**2))

def diagnostics(state,F,p,res):
    x=coordinates(p);dx=p.length/p.nx;K,R=project_modes(state,p)
    domain=(x>=-p.length/2+dx)&(x<=p.length/2-dx)
    e=(x>=2*p.sx)&domain;w=(x<=-2*p.sx)&domain
    damping=dx*float(np.sum(p.r*state[:,:2]**2)+p.eps*np.sum(state[:,2]**2))
    work=dx*float(np.sum(state[:,2]*F[:,2]))
    weights=(-1.)**np.arange(p.modes)
    mirror=state*weights[None,None,:]*np.array([1,-1,1])[None,:,None]
    total=energy(state,dx)
    return dict(energy=total,forcing_work=work,dissipation=damping,budget_rel=abs(work-damping)/max(abs(work),1e-20),
                algebraic_rel=res,reflection_rel=float(np.linalg.norm(mirror-state)/max(np.linalg.norm(state),1e-20)),
                kelvin_energy_fraction=energy(K,dx)/total,rossby1_energy_fraction=energy(R,dx)/total,
                rest_energy_fraction=energy(state-K-R,dx)/total,
                east_kelvin_share=energy(K[e],dx)/(energy(K[e],dx)+energy(K[w],dx)),
                west_rossby1_share=energy(R[w],dx)/(energy(R[e],dx)+energy(R[w],dx)),
                energy_east_outside=energy(state[e],dx),energy_west_outside=energy(state[w],dx))

def kelvin_convolution(F,p,subdiv=12):
    """Independent periodic real-space retarded Green function, via quadrature."""
    if p.r!=p.eps or p.beta_factor!=1:raise ValueError("Analytic decoupling used here assumes equal damping and reference beta")
    x=coordinates(p);dx=p.length/p.nx
    s=np.arange(p.nx*subdiv)*dx/subdiv
    # Smooth periodic Fourier interpolation for input only; integrate pointwise with exp(-r s).
    hats=np.fft.rfft(F[:,2,0]);ks=2*np.pi*np.fft.rfftfreq(p.nx,dx)
    fine=np.fft.irfft(hats,n=p.nx*subdiv)*subdiv
    # This quadrature uses the left and right endpoints of [0,L] with trapezoid weights.
    result=[]
    decay=np.exp(-p.r*s);den=-np.expm1(-p.r*p.length)
    for i in range(p.nx):
        v=fine[(i*subdiv-np.arange(len(s)))%len(fine)]
        result.append((np.sum(decay*v)-.5*den*v[0])*(dx/subdiv)/(2*den))
    return np.asarray(result)

def rk4_fd(p,tfinal=65.,dt=.075):
    """Independent centered 2nd-order x, RK4 in time. Hermite y retained."""
    F=source(p);Y,D=hermite_operators(p.modes);Y*=p.beta_factor
    dx=p.length/p.nx
    def rhs(s):
        ddx=(np.roll(s,-1,axis=0)-np.roll(s,1,axis=0))/(2*dx)
        u,v,h=s[:,0],s[:,1],s[:,2]
        return np.stack([v@Y.T-ddx[:,2]-p.r*u,-u@Y.T-h@D.T-p.r*v,
                        -ddx[:,0]-v@D.T-p.eps*h+F[:,2]],axis=1)
    n=int(np.ceil(tfinal/dt));dt=tfinal/n;s=np.zeros_like(F)
    for _ in range(n):
        a=rhs(s);b=rhs(s+dt*a/2);c=rhs(s+dt*b/2);d=rhs(s+dt*c)
        s+=dt*(a+2*b+2*c+d)/6
    return s

def packets(nx=384,length=96.,k0=.65,width=.16):
    """Free, exact linear modal packets. Complex amplitudes, plotted as envelope energy."""
    x=(np.arange(nx)-nx//2)*length/nx;k=2*np.pi*np.fft.fftfreq(nx,length/nx)
    t=np.linspace(0,14,71);a=np.exp(-.5*((k-k0)/width)**2)*(k>0)
    wr=np.array([np.linalg.eigvalsh(1j*block(j))[1] for j in k])
    vg=(2*k*wr+1)/(3*wr**2-k*k-3)
    env=[];stats=[]
    for w,g in [(k,np.ones_like(k)),(wr,vg)]:
        z=np.fft.fftshift(np.fft.ifft(a[None,:]*np.exp(-1j*t[:,None]*w),axis=1),axes=1)
        e=np.abs(z)**2
        center=np.unwrap(np.angle(e@np.exp(2j*np.pi*x/length)))*length/(2*np.pi)
        stats.append(dict(measured=float(np.polyfit(t,center,1)[0]),theory=float(np.average(g,weights=a*a)),
                           energy_drift=float(np.ptp(e.sum(1))/e[0].sum())))
        env.append(e/e.max())
    return x,t,env,stats

def analytic_symmetric(F,p):
    """Closed block elimination for a forcing consisting only of phi0, equal damping."""
    if p.beta_factor!=1 or not np.isclose(p.r,p.eps) or np.linalg.norm(F[:,2,1:])>1e-10*np.linalg.norm(F[:,2,0]):
        raise ValueError("Requires equal damping and pure ground-state meridional forcing")
    f=np.fft.rfft(F[:,2,0])/np.sqrt(2.)
    k=2*np.pi*np.fft.rfftfreq(p.nx,p.length/p.nx)
    if p.nx%2==0:k[-1]=0.
    d=p.r;rp=d+1j*k;rm=d-1j*k
    p0=f/rp;v=f/rm/(d+2/rp+1/rm);p2=np.sqrt(2)*v/rp;m0=(f-v)/rm
    z=np.zeros((len(k),3,p.modes),complex)
    z[:,0,0]=(p0-m0)/np.sqrt(2);z[:,2,0]=(p0+m0)/np.sqrt(2)
    z[:,0,2]=p2/np.sqrt(2);z[:,2,2]=p2/np.sqrt(2);z[:,1,1]=v
    return np.fft.irfft(z,n=p.nx,axis=0)

def switch_off(K,R,p):
    """Evolve each previously forced branch after its heat source is removed."""
    if p.r!=p.eps:raise ValueError("Requires equal drag and radiative damping")
    nx=p.nx;length=p.length;t=np.linspace(0,12,61);x=coordinates(p)
    k=2*np.pi*np.fft.fftfreq(nx,length/nx)
    if nx%2==0:k[nx//2]=0.
    wr=np.array([np.linalg.eigvalsh(1j*block(j))[1] for j in k])
    rows=[];profiles=[]
    for name,s,omega in [("Kelvin",K,k),("Rossby_n1",R,wr)]:
        z=np.fft.fft(s,axis=0)
        evolved=np.fft.ifft(z[None,:,:,:]*np.exp((-p.r-1j*omega[None,:])*t[:,None])[:,:,None,None],axis=1).real
        e=np.sum(evolved**2,axis=(2,3))*.5;cir=circ_center(e,x,length)
        scaled=e*np.exp(2*p.r*t[:,None])
        profiles.append(scaled/scaled.max())
        for j,tm in enumerate(t):rows.append(dict(mode=name,t=float(tm),center=float(cir[j]),displacement=float(cir[j]-cir[0]),
                                     energy_ratio=float(e[j].sum()/e[0].sum()),expected_ratio=float(np.exp(-2*p.r*tm))))
    return x,t,profiles,rows

def circ_center(en,x,length):
    return np.unwrap(np.angle(en@np.exp(2j*np.pi*x/length)))*length/(2*np.pi)
