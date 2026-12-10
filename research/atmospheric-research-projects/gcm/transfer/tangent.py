"""Analytic, single-Fourier-order linearization at a dry balanced zonal jet."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from jet import Block,DAY

def matrix(c,base,m,vectors=None):
    bl=Block(c,m)
    n=bl.n if vectors is None else vectors.shape[1]
    L=c.levels; D=bl.width; a=c.grid.radius; mu=c.grid.mu
    cos=np.sqrt(1-mu**2); w=c.grid.weights
    B=c.grid._basis[m,:,m:]; dB=c.grid._basis_dmu[m,:,m:]
    k2=c._k2[m:]; inv=-1/k2
    def synth(x): return x@B.T
    def proj(x): return x@(B*w[:,None])
    def grad(x): return ((1j*m/a)*synth(x)/cos,(x@dB.T)*cos/a)
    def div(u,v):
        return ((1j*m)*(u/cos)@(B*w[:,None])-(v*cos)@(dB*w[:,None]))/a
    fields=c.fields(base)
    u0=fields['u'][:,:,0];T0=fields['temperature'][:,:,0]
    absz=c._synthesize(base[c.z])[:,:,0]+c._f[:,0]
    T0_y=c._gradient(base[c.t])[1][:,:,0]
    # Each row is a seed column, all advanced in a single (latitude-only) pass.
    directions=np.eye(n,dtype=complex) if vectors is None else vectors.T
    X=directions.reshape(n,3*L+1,D)*bl.scales[None,:,None]
    z,d,temp,P=X[:,:L],X[:,L:2*L],X[:,2*L:3*L],X[:,-1]
    px,py=grad(P)
    zx,zy=grad(z*inv); dx,dy=grad(d*inv)
    u,v=dx-zy,dy+zx
    massdiv=div(u+synth(P)[:,None,:]*u0,v)
    pdot=-np.einsum('k,jkl->jl',c.ds,massdiv)
    dp=synth(pdot)
    flux=np.zeros((n,L+1,len(mu)),complex)
    flux[:,1:-1,:]=-np.cumsum((synth(massdiv)+dp[:,None,:])*c.ds[None,:,None],axis=1)[:,:-1,:]
    def adv0(f):
        face=np.zeros_like(flux);face[:,1:-1,:]=flux[:,1:-1,:]*(f[1:]+f[:-1])[None,:,:]/2
        return (np.diff(face,axis=1)-f[None,:,:]*np.diff(flux,axis=1))/c.ds[None,:,None]
    ax=absz*v-c.rd*T0*px[:,None,:]-adv0(u0)
    ay=-absz*u-synth(z)*u0-c.rd*T0*py[:,None,:]
    bern=c.rd*np.einsum('kh,jhl->jkl',c._hydro,temp)+proj(u0*u)
    zt=div(ay,-ax);dt=div(ax,ay)+k2*bern
    omega=dp[:,None,:]+u0*px[:,None,:]+(flux[:,:-1]+flux[:,1:])/(2*c.sigma[None,:,None])
    tt=proj(-u0*grad(temp)[0]-v*T0_y-adv0(T0)+c.rd/c.cp*T0*omega)
    return (np.concatenate((zt,dt,tt,pdot[:,None,:]),axis=1)/bl.scales[None,:,None]).reshape(n,bl.n).T

def damping(c,m,ref,rate):
    """Physical amplitude damping rate specified in day^-1 at spherical degree ref."""
    ell=np.arange(m,c.grid.truncation+1)
    lam=rate*(ell*(ell+1)/(ref*(ref+1)))**4/DAY
    lam[ell<=1]=0
    return np.tile(lam,3*c.levels+1)
