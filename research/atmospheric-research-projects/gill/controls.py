"""Direction reversal when beta changes sign, and a steady Kelvin ambiguity."""
from dataclasses import replace
import numpy as np
from model import Params,steady

def beta_controls(p):
    orig=steady(p)[0];inds=(-np.arange(p.nx))%p.nx
    physical_reflection=orig[inds]*np.array([-1,1,1])[None,:,None]
    rows=[]
    for b in [1.,0.,-1.]:
        sol,F,res=steady(replace(p,beta_factor=b))
        h=sol[:,2];sref=sol[inds]*np.array([-1,1,1])[None,:,None]
        rows.append(dict(beta_factor=b,h_x_reflection_relative=np.linalg.norm(h-h[inds])/np.linalg.norm(h),
                         full_self_reflection_relative=np.linalg.norm(sol-sref)/np.linalg.norm(sol),
                         relative_to_x_reflected_positive_beta=np.linalg.norm(sol-physical_reflection)/np.linalg.norm(orig),
                         algebraic_rel=res))
    return rows
def stationary_ambiguity():
    circumference=4.e7;nx=512;x=(np.arange(nx)-nx//2)*circumference/nx
    k=2*np.pi*np.fft.rfftfreq(nx,circumference/nx);k[-1]=0
    F=np.fft.rfft(-np.exp(-.5*(x/1.8e6)**2));ref=None;rows=[]
    for c,tau,amp in [(16.,4.,1.),(32.,2.,1.),(32.,2.,2.)]:
        r=1/(tau*86400);h=np.fft.irfft(F*amp/(r+1j*k*c),n=nx)
        if ref is None:ref=h.copy()
        fact=np.linalg.norm(h)/np.linalg.norm(ref)
        rows.append(dict(c_mps=c,decay_days=tau,source_amplitude=amp,tail_scale_km=c/r/1000,
                         amplitude_relative=fact,normalized_shape_difference=float(np.linalg.norm(h/fact-ref)/np.linalg.norm(ref))))
    return rows
