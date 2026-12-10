"""Check selected observed powers with direct exponential sums independent of the FFT routine."""
import json
from pathlib import Path
import numpy as np
from run import ROOT, load_data

def direct_bins(raw,lat,ks=(1,-1,4,-4),js=(2,3,15,20)):
    T=len(raw); w=128; nx=raw.shape[2]
    t=np.arange(T)
    A=np.column_stack([np.ones(T)]+[fn(t*h*2*np.pi/365.2425) for h in (1,2,3) for fn in (np.sin,np.cos)])
    flat=raw.astype(float).reshape(T,-1)
    coeff=np.linalg.solve(A.T@A,A.T@flat)
    data=(flat-A@coeff).reshape(raw.shape)
    counts=np.cos(np.deg2rad(lat.astype(float)))
    weights=counts/counts.sum()
    taper=np.hanning(w)
    t=np.arange(w)
    design=np.stack((np.ones(w),t-t.mean()),axis=1)
    pre=np.exp(-2j*np.pi*np.array(js)[:,None]*t[None,:]/w)*taper
    E=np.exp(2j*np.pi*np.arange(nx)[:,None]*np.array(ks)[None,:]/nx)/nx
    values=[]
    for start in range(0,T-w+1,64):
        # Project in longitude before parity and before making the time transform.
        v=data[start:start+w] @ E
        v=(v+v[:,::-1,:])/2
        v=v.reshape(w,-1)
        v-=design@np.linalg.solve(design.T@design,design.T@v)
        coef=(pre@v).reshape(len(js),len(lat),len(ks))
        values.append(np.sum(2*np.abs(coef)**2*weights[None,:,None],axis=1)/(w*(taper@taper)))
    return np.mean(values,axis=0)

if __name__=="__main__":
    x,lat,lon,date=load_data(ROOT/"data/olr.npz")
    ks=(1,-1,4,-4);js=(2,3,15,20)
    d=direct_bins(x,lat,ks,js)
    with np.load(ROOT/"outputs/spectrum.npz") as ds:
        idx=[np.flatnonzero(ds["k"]==k)[0] for k in ks]
        p=ds["symmetric"][np.ix_(js,idx)]
    rel=float(np.max(np.abs(p-d)/np.maximum(abs(d),1e-10)))
    if not np.allclose(p,d,rtol=2e-6,atol=2e-8):raise RuntimeError("Direct spatial-temporal verification failed")
    print(f"Verified {d.size} observed frequency-wavenumber cells. Maximum relative difference: {rel:.3e}")
