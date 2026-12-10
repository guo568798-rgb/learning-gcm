"""A discretely balanced dry spherical jet. Operates on the real upstream core."""
import numpy as np

DAY=86400.

def average(core,a):
    return np.einsum('...y,y->...',np.mean(a,axis=-1),core.grid.weights)/2

def background(core, peak=55.):
    # u = U_k cos(phi) F(mu). Normalize F so max cos(phi)F = 1.
    s=core.sigma
    mu=core.grid.mu
    b=1/(.4*.6**1.5)
    F=b*mu**2*(1-mu**2)
    # For a zonal wind balanced in spherical gradient wind, dPhi/dmu =
    # -2 Omega a mu U F - mu U^2 F^2 when surface pressure is constant.
    i1=b*(mu**4/4-mu**6/6)
    i2=b**2*(mu**6/6-mu**8/4+mu**10/10)
    U=peak*(1-s)
    omega=core._f[:,0]/(2*mu+1e-300)
    Omega=float(omega[0])
    phi=-2*Omega*core.grid.radius*U[:,None]*i1-U[:,None]**2*i2
    phi-=np.einsum('ky,y->k',phi,core.grid.weights)[:,None]/2
    temp=215+74*s[:,None]**.8+np.linalg.solve(core.rd*core._hydro,phi)
    u=(U[:,None]*np.sqrt(1-mu**2)*F)[:,:,None]
    state=core.from_fields(u,0,temp[:,:,None],0,core.reference_pressure)
    th=temp/s[:,None]**(core.rd/core.cp)
    stats={'min_temperature_K':float(np.min(temp)),
           'max_temperature_K':float(np.max(temp)),
           'min_upper_minus_lower_theta_K':float(np.min(th[:-1]-th[1:])),
           'peak_grid_wind_m_s':float(np.max(u))}
    tendency=core.tendency(state)
    # Units of these initial, unforced, continuous-in-time residuals differ.
    for k, key in [(core.z,'zeta_s-2'),(core.d,'div_s-2'),(core.t,'T_K_s'),(-1,'P_over_p0_s-1')]:
        stats['max_abs_tendency_'+key]=float(abs(core._synthesize(tendency[k])).max())
    return state,stats

class Block:
    """Represent one zonal wavenumber of zeta, divergence, T and ps/p0."""
    def __init__(self,core,m):
        L=core.levels
        self.core,self.m=core,m
        self.rows=np.r_[np.arange(3*L),4*L]
        self.scales=np.r_[np.full(2*L,1.e-5), np.ones(L), .01]
        self.width=core.grid.truncation-m+1
        self.n=len(self.rows)*self.width

    def unpack(self,vec):
        S=np.zeros(self.core.state_shape,complex)
        S[self.rows,self.m,self.m:]=vec.reshape(-1,self.width)*self.scales[:,None]
        return S

    def pack(self,S):
        return (S[self.rows,self.m,self.m:]/self.scales[:,None]).reshape(-1)

def linear_matrix(core,base,block,epsilon=.01):
    # Different m blocks decouple exactly about a zonally symmetric background.
    # Perturb one real spectral coefficient: quadrature follows from zonal
    # translation symmetry. Central differences exclude O(eps^2) self-products.
    cols=[]
    direction=np.zeros(block.n)
    for i in range(block.n):
        direction[i]=epsilon
        e=block.unpack(direction)
        cols.append(block.pack(core.tendency(base+e)-core.tendency(base-e))/(2*epsilon))
        direction[i]=0.
    return np.asarray(cols).T

def eigensystem(core,base,block,epsilon=.01):
    J=linear_matrix(core,base,block,epsilon)
    vals,vecs=np.linalg.eig(J)
    order=np.argsort(vals.real)[::-1]
    lam=vals[order[0]]
    # The symmetric jets may support close or nearly degenerate eigenvalues.
    v=vecs[:,order[0]]
    v*=np.exp(-1j*np.angle(v[np.argmax(abs(v))]))
    err=np.linalg.norm(J@v-lam*v)/(np.linalg.norm(v)*abs(lam))
    perturb=block.unpack(v)
    u,w=core._wind(perturb)
    rms=np.sqrt(np.sum(core.ds*average(core,u*u+w*w)))
    return lam,perturb/rms,vals[order],float(err),J

def check_jvp(core,base,block,J):
    # Independent complex random direction at another differencing interval.
    rng=np.random.default_rng(1729+block.m)
    h=(rng.normal(size=block.n)+1j*rng.normal(size=block.n))/np.sqrt(block.n)
    eps=.003
    delta=block.unpack(h)*eps
    x=(core.tendency(base+delta)-core.tendency(base-delta))/(2*eps)
    y=J@h
    return float(np.linalg.norm(block.pack(x)-y)/np.linalg.norm(y))

def measure(core,base,ctrl,st,seed,m):
    f=core.fields(st); c=core.fields(ctrl)
    du=f['u']-c['u']; dv=f['v']-c['v']
    dT=f['temperature']-c['temperature']
    ps=f['surface_pressure']
    u0,v0=core._wind(ctrl-base)
    rms=np.sqrt(np.sum(core.ds*average(core,du*du+dv*dv)))
    # The dry perturbation KE below is per unit horizontal area, using the
    # constant base surface pressure. No nonlinear cross-term is included.
    E=.5*(core.reference_pressure/core.gravity)*rms*rms
    # Complex modal fit using wind coefficient inner product would require
    # a latitude metric. Use a scaled-state Euclidean complex projection
    # separately from the physical wind RMS/energy.
    block=Block(core,m)
    a,b=block.pack(seed),block.pack(st-ctrl)
    alpha=np.vdot(a,b)/np.vdot(a,a)
    shape_error=float(np.linalg.norm(b-alpha*a)/max(np.linalg.norm(b),1e-240))
    return {'wind_rms_m_s':float(rms),'perturbation_ke_J_m2':float(E),
            'mode_abs_m_s':float(abs(alpha)),'phase_rad':float(np.angle(alpha)),
            'shape_residual_fraction':shape_error,
            'control_wind_drift_rms_m_s':float(np.sqrt(np.sum(core.ds*average(core,u0*u0+v0*v0)))),
            'pressure_mass_relative_drift':float(average(core,ps)/core.reference_pressure-1),
            'minimum_ps_Pa':float(ps.min()),'minimum_T_K':float(f['temperature'].min()),
            'deltaT_rms_K':float(np.sqrt(np.sum(core.ds*average(core,dT*dT)))),
            'north_poleward_heat_flux_K_m_s':float(np.sum(core.ds*average(core,dv*dT*(core.grid.mu[None,:,None]>0)))*2)}
