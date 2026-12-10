"""Sensitivity of onset definitions and an alternative nonlinear forecast baseline."""
import numpy as np
from study import ROOT,PRESS,events,pair,read,write,stamp


def knn_features(w,t,add):
    v=[w[t-k,PRESS.index(50)] for k in (0,3,6,9,12)]
    if add: v += [w[t-k,PRESS.index(30)] for k in (0,3,6)]
    return np.array(v)

def analog(w,t,h,add,k=15):
    # Historical analog states and labels must both be available at issue month.
    ts=np.arange(12,t-h+1)
    X=np.array([knn_features(w,i,add) for i in ts])
    sd=X.std(0);sd[sd<1e-8]=1.
    d=np.mean(((X-knn_features(w,t,add))/sd)**2,axis=1)
    idx=np.argsort(d,kind="stable")[:k]
    return float(w[ts[idx]+h,PRESS.index(50)].mean())

def main():
    w,_,_=read();out=ROOT/"results";out.mkdir(exist_ok=True)
    rr=[]
    for threshold in (1.,2.,3.):
        for length in (2,3,4):
            for s in (1,-1):
                x=[i for i,k in events(w[:,PRESS.index(30)],threshold,length) if k==s]
                y=[i for i,k in events(w[:,PRESS.index(50)],threshold,length) if k==s]
                for lim in (12,15,18):
                    m=pair(x,y,lim);lags=[b-a for a,b in m]
                    rr.append(dict(threshold_ms=threshold,consecutive_months=length,paired_window_months=lim,
                                   phase="westerly" if s==1 else "easterly",upper_onsets=len(x),lower_onsets=len(y),
                                   matched=len(m),mean_lag_months=np.mean(lags),median_lag=np.median(lags),
                                   min_lag=min(lags),max_lag=max(lags)))
    write(out/"onset_sensitivity.csv",rr)
    sc=[];pr=[];confidence=[]
    for h in (3,6):
        targets=np.arange(288,600)
        Y=w[targets,PRESS.index(50)]
        preds=np.array([[analog(w,t-h,h,add) for t in targets] for add in (False,True)])
        er=(preds-Y)**2
        ev=[i for i,k in events(w[:,PRESS.index(30)]) if k==1]
        blocks=[(a,b) for a,b in zip(ev,ev[1:]) if a>=288 and b<=600]
        sums=np.array([[*er[:,(targets>=a)&(targets<b)].sum(1),b-a] for a,b in blocks])
        rg=np.random.default_rng(300050+h)
        sm=sums[rg.integers(0,len(blocks),size=(12000,len(blocks)))].sum(1)
        d=lambda v:np.sqrt(v[...,0]/v[...,2])-np.sqrt(v[...,1]/v[...,2])
        ci=np.quantile(d(sm),[.025,.975])
        confidence.append(dict(lead=h,sample="complete_30hpa_westerly_cycles",cycles=len(blocks),months=int(sums[:,2].sum()),
                               gain_ms=d(sums.sum(0)),ci_low=ci[0],ci_high=ci[1]))
        n=len(Y); b=28; st=rg.integers(0,n,(12000,(n+b-1)//b)); ix=((st[:,:,None]+np.arange(b))%n).reshape(len(st),-1)[:,:n]
        gains=np.sqrt(er[0][ix].mean(1))-np.sqrt(er[1][ix].mean(1));ci=np.quantile(gains,[.025,.975])
        confidence.append(dict(lead=h,sample="all_test_months_28month_blocks",cycles="",months=n,
                               gain_ms=np.sqrt(er[0].mean())-np.sqrt(er[1].mean()),ci_low=ci[0],ci_high=ci[1]))
        for era,ix in [("2000-2025",np.ones(len(Y),bool)),("2000-2011",targets<432),("2012-2025",targets>=432)]:
            a,b=np.sqrt(er[:,ix].mean(1))
            sc.append(dict(era=era,lead=h,k=15,rmse_lower_only_ms=a,rmse_lower_upper_ms=b,improvement_ms=a-b))
        for j,t in enumerate(targets):
            pr.append(dict(lead=h,origin=stamp(t-h),target=stamp(t),observed50_ms=Y[j],
                           analog_lower_only=float(preds[0,j]),analog_lower_upper=float(preds[1,j])))
    write(out/"analog_sensitivity.csv",sc);write(out/"analog_predictions.csv",pr);write(out/"analog_uncertainty.csv",confidence)
    print("54 onset sensitivity settings, 624 nonlinear paired analog forecasts")

if __name__=="__main__": main()
