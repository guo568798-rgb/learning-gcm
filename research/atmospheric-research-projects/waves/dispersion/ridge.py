"""Predeclared local log-power ridge and blocked cross-validation; NumPy only."""
import itertools
import numpy as np

G=9.81
CIRC=2*np.pi*6371000
FIXED=np.sqrt(G*25)
SPEEDS=np.unique(np.r_[np.arange(10,24.01,.25),FIXED])
DEFAULT_K=np.arange(3,8)

def apparent_depth(speed):
    return np.asarray(speed)**2/G

def interp_weights(f,points):
    """Exact interpolation of log power linear in log(f). Frequency zero excluded."""
    f=np.asarray(f);x=np.log(f[1:]);t=np.log(points)
    if np.any(t<x[0]) or np.any(t>x[-1]): raise ValueError("Template flanks exceed observable frequency range")
    lo=np.clip(np.searchsorted(x,t,side="right")-1,0,len(x)-2)
    delta=(t-x[lo])/(x[lo+1]-x[lo])
    eye=np.eye(len(f))
    return eye[lo+1]*(1-delta[...,None])+eye[lo+2]*delta[...,None]

def weights(f,speeds,ks,offset):
    ctr=np.asarray(speeds)[:,None]*np.asarray(ks)[None,:]*86400/CIRC
    return interp_weights(f,ctr)-.5*(interp_weights(f,ctr*np.exp(offset))+interp_weights(f,ctr*np.exp(-offset)))

def score_cube(power,f,k,ks=DEFAULT_K,speeds=SPEEDS,offset=.22):
    """Input [years,f,k]. Output [year,direction,c,observed_k,target_k]."""
    k=np.asarray(k);ks=np.asarray(ks)
    pos=np.array([np.flatnonzero(k==x)[0] for x in ks]);neg=np.array([np.flatnonzero(k==-x)[0] for x in ks])
    inds=np.stack([pos,neg])
    logs=np.log(np.clip(np.asarray(power)[...,inds],np.finfo(float).tiny,None))
    H=weights(f,speeds,ks,offset)
    return np.einsum("yfdi,cjf->ydcij",logs,H,optimize=True)

def diagno(cube):return np.diagonal(cube,axis1=-2,axis2=-1).mean(-1)

def select_speed(train_scores):
    return int(np.argmax(np.mean(train_scores,axis=0)))

def fold(cube,train,out,speeds=SPEEDS):
    train=np.asarray(train,dtype=int)
    if len(train)==0 or out in train:raise ValueError("Training years must be disjoint from test year")
    curves=diagno(cube); ce=curves[train,0].mean(0)
    idx=select_speed(curves[train,0])
    fidx=int(np.argmin(np.abs(speeds-FIXED)))
    if not np.isclose(speeds[fidx],FIXED):raise ValueError("Missing fixed model speed")
    matrix=cube[out,0,idx]
    ident=np.diag(matrix).mean()
    perm=np.array([matrix[np.arange(len(p)),list(p)].mean() for p in itertools.permutations(range(len(matrix)))])
    close=np.asarray(speeds)[ce>=ce[idx]-.05]
    # Summarize min/max as a bounding span. A near-optimal set can be disconnected.
    return dict(index=idx,c=float(speeds[idx]),h_apparent=float(apparent_depth(speeds[idx])),
        train_score=float(ce[idx]),close_min=float(close.min()),close_max=float(close.max()),
        n_near=int(len(close)),east=float(ident),west=float(curves[out,1,idx]),
        fixed_east=float(curves[out,0,fidx]),gain_fixed=float(ident-curves[out,0,fidx]),
        gain_west=float(ident-curves[out,1,idx]),gain_permutation_median=float(ident-np.median(perm)),
        perm_upper_fraction=float(np.mean(perm>=ident-1e-12)),permutations=len(perm))

def scores_only(logpowers,H):
    """Synthetic arrays [...,f,k] on positive selected k; diagonal templates only."""
    return np.einsum("...fk,ckf->...c",logpowers,H,optimize=True)/H.shape[1]

def simulate(f,ks=DEFAULT_K,draws=128,seed=53741):
    """Ideal spectrum family. Samples have gamma power scatter; changing means is explicit."""
    ks=np.asarray(ks)
    # positive frequencies only in scoring. f[0] is arbitrary finite placeholder.
    ff=np.maximum(f,f[1]/2)[:,None]
    vb=ff*CIRC/(86400*ks)
    base=(ff/.1)**-1.8*(ks[None,:]/5)**-1.2
    H=weights(f,SPEEDS,ks,.22)
    def bump(v,width=.115):return np.exp(-.5*(np.log(vb/v)/width)**2)
    only=ks==4
    examples={
        "power_law_red":base,
        "coherent_multik_16":base*(1+2.8*bump(16)),
        "single_k4_16":base*(1+2.8*bump(16)*only[None,:]),
        "two_speeds_12_20":base*(1+2.0*bump(12)+2.0*bump(20)),
        "broad_speeds_16":base*(1+2.8*bump(16,.30)),
        # A narrow fixed temporal frequency (e.g. a harmonic) is not a Kelvin line.
        "fixed_period_6d":base*(1+3*np.exp(-.5*(np.log(ff/(1/6))/.095)**2)),
        "doppler12_plus4_or16_plus0":base*(1+2.8*bump(12+4)),
    }
    truth={"coherent_multik_16":16,"single_k4_16":16,"broad_speeds_16":16,"doppler12_plus4_or16_plus0":16}
    rng=np.random.default_rng(seed)
    # Common random numbers isolate the population-spectrum effect across cases.
    noise=np.log(rng.gamma(4,1/4,size=(draws,5,len(f),len(ks))))
    noise_scores=scores_only(noise,H)
    out=[]
    fixed=int(np.flatnonzero(SPEEDS==FIXED)[0])
    for name,pop in examples.items():
        popcurve=scores_only(np.log(pop),H)
        cv=noise_scores+popcurve[None,None,:]
        held=[]; cs=[]; gain=[]
        for y in range(5):
            pick=np.argmax(np.delete(cv,y,axis=1).mean(1),axis=-1)
            sc=cv[np.arange(draws),y,pick];cs.extend(SPEEDS[pick]);held.extend(sc);gain.extend(sc-cv[:,y,fixed])
        cs=np.asarray(cs);peak=float(popcurve.max()); nopt=SPEEDS[popcurve>=peak-.05]
        out.append(dict(case=name,draws=draws,folds=len(cs),population_peak=peak,population_c=float(SPEEDS[popcurve.argmax()]) if np.ptp(popcurve)>1e-10 else None,
            population_near_min=float(nopt.min()),population_near_max=float(nopt.max()),c_q10=float(np.quantile(cs,.1)),
            c_median=float(np.median(cs)),c_q90=float(np.quantile(cs,.9)),held_score=float(np.mean(held)),mean_gain_fixed=float(np.mean(gain)),
            within_2_mps=float(np.mean(abs(cs-truth[name])<=2)) if name in truth else None))
    return out
