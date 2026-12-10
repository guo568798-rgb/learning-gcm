"""Fixed-forcing cooling impulses, in equal-area temperature units. NumPy only."""
from pathlib import Path
import csv
import numpy as np
from spectral_check import A, B, ICE, Model


def pulse_experiment(s=1310., modes=28, dt=.2, tolerance_K=.01, time_limit_yr=1200):
    """Bracket three shape-dependent transitions. Return measured, locked outcomes."""
    m=Model(modes)
    initial=m.uniform(s,.32)
    initial[0]=3.
    warm,lambda_w=m.equilibrium(initial,s)
    cold,lambda_c=m.equilibrium(m.uniform(s,ICE),s)
    assert warm[0]>-5 and cold[0]<-25 and min(lambda_w,lambda_c)>0
    profiles=np.eye(modes)[[0,0,0]].copy()
    # p[1] is sqrt(5) P2. Across 0<=mu<=1 the mean of P2 vanishes.
    profiles[:,1]=np.array([-1.,0.,1.])/np.sqrt(5)
    assert np.max(np.abs(m.w @ (m.p@profiles.T)-1.))<1e-10
    assert np.min(m.p@profiles.T)>0.
    C=4.
    z=m.lam*dt/C
    e=np.exp(-z)
    coeff1=-np.expm1(-z)/m.lam
    coeff2=(np.expm1(-z)+z)*dt/C/z**2
    def heat(x):
        ab=m.absorb(m.p@x)[0]
        return s*(m.pw@(m.sun[:,None]*ab))-A*m.e0[:,None]
    def classify(amps,indices):
        x=warm[:,None]-profiles[indices,:].T*amps
        outcome=np.zeros(len(amps),dtype=int)
        times=np.zeros(len(amps),dtype=float)
        for i in range(1,int(time_limit_yr/dt)+1):
            active=outcome==0
            xx=x[:,active]
            h=heat(xx)
            pred=e[:,None]*xx+coeff1[:,None]*h
            x[:,active]=pred+coeff2[:,None]*(heat(pred)-h)
            if i%max(1,int(2/dt))==0:
                # Entire temperature profile within 0.05 K of an independently
                # computed stable equilibrium; reject stalled transient records.
                to_warm=np.max(np.abs(m.p@(x-warm[:,None])),axis=0)
                to_cold=np.max(np.abs(m.p@(x-cold[:,None])),axis=0)
                warm_now=(to_warm<.05)&active
                cold_now=(to_cold<.05)&active
                outcome[warm_now]=1;outcome[cold_now]=-1
                times[warm_now|cold_now]=i*dt
                if np.all(outcome): return outcome,times
        raise RuntimeError(f"At least one unresolved time trajectory at S={s}, amp={amps} K")
    # First observe monotonic switching across a coarse amplitude scan;
    # bisection then narrows the one empirically observed crossing.
    grid=np.arange(0.,51.,2.)
    am=np.tile(grid,3); labels=np.repeat(np.arange(3),len(grid))
    codes,_=classify(am,labels)
    coarse=codes.reshape(3,-1)
    assert np.all(coarse[:,0]==1) and np.all(coarse[:,-1]==-1)
    assert np.all(np.sum(coarse[:,:-1]!=coarse[:,1:],axis=1)==1)
    switches=np.argmax(coarse==-1,axis=1)
    lo,hi=grid[switches-1].copy(),grid[switches].copy()
    while np.max(hi-lo)>tolerance_K:
        mid=(lo+hi)/2
        outcomes,_=classify(mid,np.arange(3))
        lo=np.where(outcomes==1,mid,lo)
        hi=np.where(outcomes==-1,mid,hi)
    final,times=classify(np.r_[lo,hi],np.r_[np.arange(3),np.arange(3)])
    assert np.all(final[:3]==1) and np.all(final[3:]==-1)
    out=[]
    for k,name in enumerate(("equator_weighted","uniform","pole_weighted")):
        out.append(dict(solar_W_m2=s,modes=modes,dt_years=dt,profile=name,
                        max_coarse_scan_K=float(grid[-1]),warm_mean_C=warm[0],snowball_mean_C=cold[0],
                        largest_tested_return_K=lo[k],smallest_tested_freeze_K=hi[k],
                        last_warm_convergence_years=times[k],first_cold_convergence_years=times[k+3]))
    return out


def main():
    rows=[]
    for s,n,dt in [(1300.,28,.2),(1310.,28,.2),(1320.,28,.2),
                   (1310.,28,.1),(1310.,40,.1),(1310.,40,.05)]:
        rr=pulse_experiment(s,n,dt); rows+=rr
        print(s,n,dt,[(r['largest_tested_return_K'],r['smallest_tested_freeze_K']) for r in rr],flush=True)
    path=Path(__file__).resolve().parent/"pulse_thresholds.csv"
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


if __name__=="__main__":
    main()
