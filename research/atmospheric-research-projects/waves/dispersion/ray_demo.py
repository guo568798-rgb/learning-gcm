"""Idealized scalar advection on a circle with a stationary prescribed zonal current."""
import numpy as np
from ridge import CIRC,G,SPEEDS,DEFAULT_K,score_cube,diagno

def phase_map(nx,c=16.0,mean_u=0.,amp=0.):
    # Midpoint travel times between grid nodes close the periodic path.
    edges=np.arange(nx)/nx*2*np.pi
    mid=edges+np.pi/nx
    local=c+mean_u+amp*np.sin(mid)
    if local.min()<=0:raise ValueError("This simple unidirectional model has no crossing of zero speed")
    dt=CIRC/nx/local
    travel=dt.sum()
    phase=np.r_[0,np.cumsum(dt)[:-1]]/travel*2*np.pi
    return phase,travel/86400,local

def signal(t,nx,ks,phases,amps,c=16.,mean_u=0.,amp=0.,standing=False):
    phase,travel,local=phase_map(nx,c,mean_u,amp)
    q=np.zeros((len(t),nx))
    for k,p,a in zip(ks,phases,amps):
        f=k/travel
        if standing:
            q+=a*np.cos(k*phase[None,:]+p)*np.cos(2*np.pi*f*t[:,None])
        else:q+=a*np.cos(k*phase[None,:]+p-2*np.pi*f*t[:,None])
    return q

def experiment():
    # Imports from the frozen parent project available from run_dispersion.
    from spectra import axes,per_window,temporal
    scenarios=[("16_still",16,0,0,False,False),("12_plus4",12,4,0,False,False),
            ("16_variable_current",16,0,5,False,False),("single_shape_harmonics",16,0,0,False,True),
            ("standing",16,0,0,True,False)]
    nx=72;t=np.arange(365);f,k=axes(128,nx);outs=[]
    for name,c,mean_u,amp,standing,locked in scenarios:
        powers=[]; rng=np.random.default_rng(83925)
        for _ in range(5):
            noise=rng.normal(0,1.0,(len(t),nx))
            for n in range(1,len(t)):noise[n]=.78*noise[n-1]+.626*noise[n]
            phi=rng.uniform(0,2*np.pi,5)
            ks=[3,6] if locked else DEFAULT_K
            phases=[phi[0],2*phi[0]] if locked else phi
            amps=[1.0,.6] if locked else [1.0]*len(ks)
            q=signal(t,nx,ks,phases,amps,c,mean_u,amp,standing)+noise
            z=temporal(q[:,None,:],128,np.arange(0,len(t)-128+1,64))
            powers.append(per_window(z,np.ones(1)).mean(0))
        cube=score_cube(np.array(powers),f,k)
        curves=diagno(cube);peaks=[];es=[];ws=[]
        for y in range(5):
            idx=np.argmax(np.delete(curves[:,0],y,axis=0).mean(0))
            peaks.append(SPEEDS[idx]);es.append(curves[y,0,idx]);ws.append(curves[y,1,idx])
        phase,travel,local=phase_map(nx,c,mean_u,amp)
        outs.append(dict(case=name,intrinsic_mps=c,mean_current_mps=mean_u,current_amplitude_mps=amp,
                        ring_travel_speed=CIRC/(travel*86400),local_speed_min=local.min(),local_speed_max=local.max(),
                        fit_min=min(peaks),fit_max=max(peaks),held_east=np.mean(es),held_west=np.mean(ws),
                        apparent_h_using_travel=(CIRC/(travel*86400))**2/G,intrinsic_h=c**2/G))
    return outs
