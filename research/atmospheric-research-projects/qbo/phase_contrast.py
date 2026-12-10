"""Pair eastward and westward onset lags inside the very same complete oscillation."""
import numpy as np
from study import ROOT,PRESS,read,events,pair,stamp,write

def main():
    w,_,_=read();u=events(w[:,PRESS.index(30)]);d=events(w[:,PRESS.index(50)])
    west=[i for i,s in u if s==1]
    matched={s:dict(pair([i for i,k in u if k==s],[i for i,k in d if k==s])) for s in (1,-1)}
    rr=[]
    for a,b in zip(west,west[1:]):
        eas=[i for i,s in u if s==-1 and a<i<b]
        if a not in matched[1] or len(eas)!=1 or eas[0] not in matched[-1]: continue
        e=eas[0]; wl=matched[1][a]-a;el=matched[-1][e]-e
        rr.append(dict(start_west30=stamp(a),next_west30=stamp(b),east30=stamp(e),
                       west_downward_lag=wl,east_downward_lag=el,east_minus_west_months=el-wl))
    write(ROOT/"results"/"within_cycle_contrast.csv",rr)
    sums=[]
    for era,rs in [("1976-2025",rr),("1976-1999",[r for r in rr if r["next_west30"]<"2000"]),
                   ("2000-2025",[r for r in rr if r["start_west30"]>="2000"])]:
        x=np.array([r["east_minus_west_months"] for r in rs]);rg=np.random.default_rng(5220+len(x))
        for b in (1,2):
            n=len(x);st=rg.integers(0,n,(12000,(n+b-1)//b))
            ix=((st[:,:,None]+np.arange(b))%n).reshape(len(st),-1)[:,:n]
            ci=np.quantile(x[ix].mean(1),[.025,.975])
            sums.append(dict(era=era,n_cycles=n,cycles_per_block=b,
                mean_easterly_minus_westerly_lag_months=x.mean(),ci_low=ci[0],ci_high=ci[1],
                cycles_easterly_slower=int(sum(x>0)),cycles_equal=int(sum(x==0))))
    write(ROOT/"results"/"within_cycle_summary.csv",sums)
    print(sums[0:2])

if __name__=="__main__":main()
