"""Singapore QBO: phase progression, variable periods and chronological hindcasts."""
from pathlib import Path
from functools import lru_cache
import csv
import hashlib
import json
import platform
import numpy as np

ROOT=Path(__file__).resolve().parent
PRESS=(70,50,40,30,20,15,10)
SEED=300050
WINDOWS={"1976-2025":(0,600),"1976-1999":(0,288),"2000-2025":(288,600)}

def stamp(t):
    return f"{1976+t//12:04d}-{1+t%12:02d}"

def write(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def read(folder=ROOT/"data"):
    rows=[];wind=[];flags=[]
    for fn in sorted(folder.glob("qbo_*.dat")):
        for l in fn.read_text(encoding="ascii").splitlines():
            l=l.ljust(60); i=len(rows);month=stamp(i)
            if l[6:10]!=month[2:4]+month[-2:]: raise ValueError(f"Date mismatch {month} {l}")
            w=[int(l[12+7*j:16+7*j])*.1 for j in range(7)]
            q=[l[17+7*j].strip() for j in range(7)]
            if not all(not f or f.isdigit() for f in q) or max(abs(n) for n in w)>80: raise ValueError(l)
            wind.append(w);flags.append(q)
            rows.append(dict(month=month,station=l[:5],**{f"u{p}_ms":round(v,1) for p,v in zip(PRESS,w)},
                             **{f"flag{p}":f for p,f in zip(PRESS,q)}))
    if len(rows)!=600: raise ValueError("Expected a complete 50-year sequence")
    return np.array(wind),np.array(flags),rows

def events(w,threshold=2.,n=3):
    """Onset = first month in a run of n above/below threshold; descriptive only."""
    old=0;out=[]
    for i in range(len(w)-n+1):
        sign=1 if np.all(w[i:i+n]>=threshold) else -1 if np.all(w[i:i+n]<=-threshold) else 0
        if sign and sign!=old:
            if old: out.append((i,sign))   # initial regime is left censored
            old=sign
    return out

def pair(x,y,limit=15):
    """One-to-one order-preserving max-cardinality then min sum absolute lag; allows either direction."""
    @lru_cache(None)
    def best(i,j):
        if i==len(x) or j==len(y): return (0,0,())
        opts=[best(i+1,j),best(i,j+1)]
        if abs(x[i]-y[j])<=limit:
            n,d,old=best(i+1,j+1);opts.append((n+1,d-abs(x[i]-y[j]),((x[i],y[j]),)+old))
        return max(opts,key=lambda z:(z[0],z[1]))
    return best(0,0)[2]

def ci_cycle(v,B=10000):
    v=np.array(v,float)
    if not len(v):return [np.nan]*2
    rng=np.random.default_rng(SEED+len(v))
    return list(np.quantile(v[rng.integers(0,len(v),size=(B,len(v)))].mean(axis=1),[.025,.975]))

def ac(x,l):
    u=x[:-l] if l else x;v=x[l:] if l else x
    return float(np.corrcoef(u,v)[0,1])

def descriptives(w,out):
    evs={p:events(w[:,j]) for j,p in enumerate(PRESS)}
    phase=lambda sign:"westerly" if sign==1 else "easterly"
    write(out/"onsets.csv",[dict(hpa=p,month=stamp(i),direction=phase(s)) for p in PRESS for i,s in evs[p]])
    periods=[]; po=[]; pairs=[];summ=[]; lags=[];spectra=[];pk=[]
    for p,e in evs.items():
        for s in [1,-1]:
            times=[i for i,k in e if k==s]
            for a,b in zip(times,times[1:]):
                periods.append(dict(hpa=p,phase=phase(s),onset=stamp(a),next_onset=stamp(b),period_months=b-a))
            for label,(lo,hi) in WINDOWS.items():
                vals=[b-a for a,b in zip(times,times[1:]) if lo<=a and b<hi]
                if not vals: continue
                low,high=ci_cycle(vals)
                po.append(dict(era=label,hpa=p,phase=phase(s),complete_cycles=len(vals),
                    mean_months=np.mean(vals),median_months=np.median(vals),min_months=min(vals),
                    max_months=max(vals),mean_boot_low=low,mean_boot_high=high))
    for upper,lower in [(10,15),(15,20),(20,30),(30,40),(40,50),(50,70),(30,50),(20,50)]:
        for s in [1,-1]:
            x=[i for i,k in evs[upper] if k==s]; y=[i for i,k in evs[lower] if k==s]
            matches=pair(x,y); identify={a:b for a,b in matches}
            for a in x:
                b=identify.get(a)
                pairs.append(dict(upper_hpa=upper,lower_hpa=lower,phase=phase(s),upper_month=stamp(a),
                                  lower_month=stamp(b) if b is not None else "",lag_months=b-a if b is not None else ""))
            for name,(lo,hi) in WINDOWS.items():
                vals=[b-a for a,b in matches if lo<=min(a,b) and max(a,b)<hi]
                if not vals: continue
                low,high=ci_cycle(vals)
                summ.append(dict(era=name,upper_hpa=upper,lower_hpa=lower,phase=phase(s),n_matched=len(vals),
                    upper_onsets_in_window=sum(lo<=a<hi for a in x),lower_onsets_in_window=sum(lo<=b<hi for b in y),
                    mean_lag=np.mean(vals),median_lag=np.median(vals),min_lag=min(vals),max_lag=max(vals),
                    positive_lags=sum(v>0 for v in vals),mean_boot_low=low,mean_boot_high=high))
        for name,(lo,hi) in WINDOWS.items():
            u=w[lo:hi,PRESS.index(upper)];v=w[lo:hi,PRESS.index(lower)]
            for lag in range(-14,15):
                a,b=(u[:len(u)-lag],v[lag:]) if lag>=0 else (u[-lag:],v[:len(v)+lag])
                lags.append(dict(era=name,upper_hpa=upper,lower_hpa=lower,lag_months=lag,
                                 correlation=float(np.corrcoef(a,b)[0,1])))
    for p in PRESS:
        for name,(lo,hi) in WINDOWS.items():
            v=w[lo:hi,PRESS.index(p)].copy();n=len(v);t=np.arange(n)
            v-=np.polyval(np.polyfit(t,v,1),t)
            nt=4096;ff=np.fft.rfftfreq(nt);keep=(ff>=1/48)&(ff<=1/10)
            tapers=np.sqrt(2/(n+1))*np.sin(np.pi*np.arange(1,4)[:,None]*(t+1)/(n+1))
            power=np.mean(abs(np.fft.rfft(tapers*v,n=nt))**2,axis=0)
            band=(ff>=1/38)&(ff<=1/18); ib=np.flatnonzero(band)[np.argmax(power[band])]
            lag=max(range(18,39),key=lambda k:ac(v,k))
            pk.append(dict(era=name,hpa=p,sine_taper_peak_months=1/ff[ib],acf_period_months=lag,acf_corr=ac(v,lag)))
            for period,amp in zip(1/ff[keep],power[keep]):
                spectra.append(dict(era=name,hpa=p,period_months=period,power=amp))
    for fn,data in [("cycle_intervals",periods),("cycle_summaries",po),("matched_onsets",pairs),
                    ("phase_lags",summ),("lag_correlations",lags),("spectral_peaks",pk),("sine_taper_spectra",spectra)]:
        write(out/(fn+".csv"),data)
    return [i for i,s in evs[30] if s==1]

LOW=(0,1,2,3,6,9,12,18,24)
UP=(0,3,6)
MODELS=("persistence","season","lower_ar","lower_plus_upper")

def feature(w,t,h,model):
    target=t+h
    ret=[np.sin(2*np.pi*(target%12)/12),np.cos(2*np.pi*(target%12)/12)]
    if model in ("lower_ar","lower_plus_upper"): ret.extend(w[t-d,PRESS.index(50)] for d in LOW)
    if model=="lower_plus_upper": ret.extend(w[t-d,PRESS.index(30)] for d in UP)
    return ret

def direct(w,t,h,model,cache=None):
    if model=="persistence": return float(w[t,PRESS.index(50)])
    if cache is None: cache=np.array([feature(w,i,h,model) for i in range(24,len(w)-h)])
    origins=np.arange(24,t-h+1) # all training targets observed by end of month t
    if len(origins)<100: raise ValueError("insufficient training history")
    X=cache[origins-24];z=cache[t-24];y=w[origins+h,PRESS.index(50)]
    mu=X.mean(0);sd=X.std(0);sd=np.where(sd>1e-10,sd,1.);X=(X-mu)/sd
    coef=np.linalg.solve(X.T@X+np.eye(X.shape[1]),X.T@(y-y.mean()))
    return float(y.mean()+((z-mu)/sd)@coef)

def forecasts(w,cycle_starts,out):
    rr=[];sc=[];boot=[];cyrows=[]
    for h in (3,6):
        cache={m:np.array([feature(w,i,h,m) for i in range(24,len(w)-h)]) for m in MODELS[1:]}
        targets=np.arange(288,600);y=w[targets,PRESS.index(50)]
        pred={m:np.array([direct(w,t-h,h,m,cache.get(m)) for t in targets]) for m in MODELS}
        err={m:(p-y)**2 for m,p in pred.items()}
        for j,t in enumerate(targets):
            rr.append(dict(lead=h,origin=stamp(t-h),target=stamp(t),last_training_target=stamp(t-h),
                        observed50_ms=y[j],**{m:arr[j] for m,arr in pred.items()}))
        for label,mx in [("2000-2025",np.ones(len(y),bool)),("2000-2011",targets<432),("2012-2025",targets>=432)]:
            for m in MODELS:
                sc.append(dict(era=label,lead=h,model=m,n=int(mx.sum()),rmse_ms=np.sqrt(err[m][mx].mean()),
                               mae_ms=np.mean(abs(y[mx]-pred[m][mx])),mean_error_ms=np.mean(pred[m][mx]-y[mx])))
        cycles=[(a,b) for a,b in zip(cycle_starts,cycle_starts[1:]) if a>=288 and b<=600]
        blocks=[]
        for a,b in cycles:
            sel=(targets>=a)&(targets<b)
            le=err["lower_ar"][sel];ue=err["lower_plus_upper"][sel]
            blocks.append([le.sum(),ue.sum(),len(le)])
            cyrows.append(dict(lead=h,from_month=stamp(a),until_exclusive=stamp(b),n=len(le),
                               rmse_lower_ms=np.sqrt(le.mean()),rmse_plus_upper_ms=np.sqrt(ue.mean())))
        arr=np.array(blocks);rng=np.random.default_rng(SEED+h)
        z=arr[rng.integers(0,len(arr),(12000,len(arr)))].sum(1); v=arr.sum(0)
        diff=lambda ar:np.sqrt(ar[...,0]/ar[...,2])-np.sqrt(ar[...,1]/ar[...,2])
        c=np.quantile(diff(z),[.025,.975])
        boot.append(dict(lead=h,sample="complete_30hpa_westerly_cycles",cycles=len(arr),months=int(v[2]),
                         improvement_rmse_ms=diff(v),ci_low=c[0],ci_high=c[1],replicates=12000))
        n=len(y);b=28; starts=rng.integers(0,n,(12000,(n+b-1)//b))
        ids=((starts[:,:,None]+np.arange(b))%n).reshape(len(starts),-1)[:,:n]
        a0,aa=err["lower_ar"],err["lower_plus_upper"]
        d=np.sqrt(a0[ids].mean(1))-np.sqrt(aa[ids].mean(1));c=np.quantile(d,[.025,.975])
        boot.append(dict(lead=h,sample="all_test_months_28month_blocks",cycles="",months=n,
                         improvement_rmse_ms=np.sqrt(a0.mean())-np.sqrt(aa.mean()),ci_low=c[0],ci_high=c[1],replicates=12000))
    for fn,data in [("forecasts",rr),("forecast_scores",sc),("prediction_uncertainty",boot),("forecast_cycles",cyrows)]:
        write(out/(fn+".csv"),data)

def main():
    w,q,rows=read();out=ROOT/"results";out.mkdir(exist_ok=True)
    write(out/"monthly.csv",rows)
    e=descriptives(w,out);forecasts(w,e,out)
    meta=dict(n_months=len(w),data_range=[stamp(0),stamp(len(w)-1)],numpy=np.__version__,python=platform.python_version(),
              cross_checked="KIT qbo.dat and Zenodo v33 independently read, all 600 rows identical after trimming trailing spaces",
              data_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/"data").glob("*.dat"))},
              flagged_count_by_level={str(p):int(np.sum(q[:,j]!="")) for j,p in enumerate(PRESS)},seed=SEED)
    (out/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    print("600 months, seven levels, transitions, spectra, correlations, and 624 matched hindcasts complete.")

if __name__=="__main__":main()
