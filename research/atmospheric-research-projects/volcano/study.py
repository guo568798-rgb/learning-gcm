"""Pinatubo monthly event study. Python 3.10+, NumPy, no network calls."""
from __future__ import annotations
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"
OUT=ROOT/"results"
EVENT=1991*12+5


def ym(t):
    y,m=divmod(int(t),12)
    return f"{y:04d}-{m+1:02d}"


def rows(path):
    return [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.strip() and not line.lstrip().startswith("#")]


def annual(path,scale,expected_min):
    d={}
    for r in rows(path):
        if len(r)<13:raise ValueError("Incomplete annual record")
        y=int(r[0])
        for i,s in enumerate(r[1:13]):
            k=12*y+i
            if k in d:raise ValueError("Duplicate calendar month")
            if "*" in s:raise ValueError("Missing observation")
            v=float(s)*scale
            if not math.isfinite(v) or v<expected_min:raise ValueError("Missing or out-of-range observation")
            d[k]=v
    return d


def read():
    g=annual(DATA/"GISTEMP.txt",.01,-4.)
    en=annual(DATA/"NINO34.txt",1.,-8.)
    a={}
    for s in rows(DATA/"AOD.txt"):
        assert len(s)==4
        yf,global_,nh,sh=map(float,s)
        y=math.floor(yf); month0=round((yf-y)*12-.5)
        assert 0<=month0<12 and abs(yf-y-(month0+.5)/12)<.001
        if 12*y+month0 in a:raise ValueError("Duplicate AOD month")
        assert 0<=min(global_,nh,sh) and max(global_,nh,sh)<2
        assert abs(.5*(nh+sh)-global_)<=.00015+1e-8
        a[12*y+month0]=(global_,nh,sh)
    t=np.arange(1950*12,2012*12)
    assert set(a)==set(g)==set(en)==set(t) and len(t)==744
    aod=np.asarray([a[i] for i in t])
    return dict(t=t,temperature=np.array([g[i] for i in t]),nino=np.array([en[i] for i in t]),aod=aod[:,0],nh=aod[:,1],sh=aod[:,2])


def lagged(x,lag):
    if not 0<=lag<len(x):raise ValueError(lag)
    if lag==0:return np.asarray(x).copy()
    return np.r_[np.full(lag,np.nan),x[:-lag]]


def window(t,anchor,low,high):
    return (t>=anchor+low)&(t<=anchor+high)


def design(d,lag=3,quadratic=False):
    t=d["t"];m=t%12
    years=(t-(1980*12+5))/120
    cols=[np.ones(len(t)),years]
    names=["constant","trend_degC_per_decade"]
    if quadratic:cols.append(years**2);names.append("quadratic_degC_per_decade2")
    for mm in range(1,12):
        cols.append((m==mm).astype(float));names.append("month_"+str(mm+1))
    if lag is not None:
        cols.append(lagged(d["nino"],lag));names.append("nino_coefficient")
    return np.stack(cols,axis=1),names


def quiet(d,threshold=.025):
    a=d["aod"]
    # All thirteen months (current and previous twelve) must be below threshold.
    u=np.zeros(len(a),dtype=bool)
    u[12:]=np.max(np.lib.stride_tricks.sliding_window_view(a,13),axis=1)<threshold
    return u


def fit(d,anchor=EVENT,lag=3,quadratic=False,threshold=.025,preonly=False):
    t=d["t"]
    X,names=design(d,lag,quadratic)
    mask=(t>=1955*12)&(t<2011*12)&quiet(d,threshold)&~window(t,EVENT,-24,36)&~window(t,anchor,-24,36)&np.isfinite(X).all(axis=1)
    if preonly: mask&=(t<EVENT-24)
    assert mask.sum()>100
    b,_,rank,_=np.linalg.lstsq(X[mask],d["temperature"][mask],rcond=None)
    assert rank==len(names)
    pred=X@b
    return d["temperature"]-pred,pred,mask,dict(zip(names,b))


def contrast(x,t,anchor=EVENT,pre=24,start=6,end=17):
    base=window(t,anchor,-pre,-1); response=window(t,anchor,start,end)
    if base.sum()!=pre or response.sum()!=end-start+1:raise ValueError("Incomplete contrast window")
    if not np.all(np.isfinite(x[base|response])):raise ValueError("Missing contrast value")
    return float(x[response].mean()-x[base].mean())


def rm5(x):
    return np.r_[np.nan,np.nan,np.convolve(x,np.ones(5)/5,mode="valid"),np.nan,np.nan]


def phase_summary(d,res):
    t=d["t"];ix=np.flatnonzero(window(t,EVENT,0,24))
    ta=ix[np.argmax(d["aod"][ix])]
    candidates=np.flatnonzero(window(t,EVENT,2,22))
    sm=rm5(res); tv=candidates[np.argmin(sm[candidates])]
    baseline=res[window(t,EVENT,-24,-1)].mean()
    return dict(aod_peak_month=ym(t[ta]),aod_peak_lag=int(t[ta]-EVENT),aod_peak=float(d["aod"][ta]),
                residual_trough_center=ym(t[tv]),residual_trough_center_lag=int(t[tv]-EVENT),
                residual_trough_window=[ym(t[tv]-2),ym(t[tv]+2)],residual_trough_minus_baseline_degC=float(sm[tv]-baseline),
                separation_of_peak_and_trough_months=int(t[tv]-t[ta]))


def placebo_anchors(d,threshold=.025):
    t=d["t"];out=[]
    for y in range(1957,2009):
        c=y*12+5
        domain=window(t,c,-24,24)
        if not (domain & window(t,EVENT,-24,24)).any() and np.all(d["aod"][domain]<threshold):
            assert domain.sum()==49
            out.append(c)
    return out


def write(name,rows):
    rows=list(rows)
    with (OUT/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        for r in rows:w.writerow({k:(round(float(v),7) if isinstance(v,(float,np.floating)) and np.isfinite(v) else "" if isinstance(v,(float,np.floating)) else v) for k,v in r.items()})


def run():
    OUT.mkdir(exist_ok=True)
    d=read(); t=d["t"];res,pred,training,b=fit(d);base=window(t,EVENT,-24,-1);post=window(t,EVENT,6,17)
    raw=contrast(d["temperature"],t);delta=contrast(res,t);phase=phase_summary(d,res)
    e3=lagged(d["nino"],3)
    main=dict(eruption_month="1991-06",pre_window=[ym(EVENT-24),ym(EVENT-1)],post_window=[ym(EVENT+6),ym(EVENT+17)],
         n_training_months=int(training.sum()),raw_pre_mean_degC=float(d["temperature"][base].mean()),
         raw_post_mean_degC=float(d["temperature"][post].mean()),raw_contrast_degC=raw,
         background_contrast_degC=contrast(pred,t),nino_contribution_degC=b["nino_coefficient"]*contrast(e3,t),
         nino_lagged_contrast_degC=contrast(e3,t),residual_contrast_degC=delta,
         background_trend_degC_per_decade=b["trend_degC_per_decade"],background_nino_slope=b["nino_coefficient"],
         pre_aod_mean=float(d["aod"][base].mean()),post_aod_mean=float(d["aod"][post].mean()),**phase)
    placebo=[]
    for anchor in placebo_anchors(d):
        r,_,mask,_=fit(d,anchor=anchor)
        placebo.append(dict(june=ym(anchor),usable_fit_months=int(mask.sum()),raw_contrast_degC=contrast(d["temperature"],t,anchor),
                       residual_contrast_degC=contrast(r,t,anchor),peak_aod_in_window=float(d["aod"][window(t,anchor,-24,24)].max())))
    v=np.array([z["residual_contrast_degC"] for z in placebo])
    main.update(placebo_count=len(v),placebo_as_cool_or_cooler=int(np.sum(v<=delta)),placebo_min=float(v.min()),placebo_median=float(np.median(v)),placebo_max=float(v.max()),
                placebo_q10_q90=np.quantile(v,[.1,.9]).tolist())
    sens=[]
    for name,lag,quad,th,pre,lo,hi,prior in [
        ("main",3,False,.025,24,6,17,False),("without_ENSO",None,False,.025,24,6,17,False),
        ("ENSO_lag0",0,False,.025,24,6,17,False),("ENSO_lag6",6,False,.025,24,6,17,False),
        ("quadratic_time",3,True,.025,24,6,17,False),("baseline_12",3,False,.025,12,6,17,False),
        ("post_12_to_23",3,False,.025,24,12,23,False),("pre_event_fit_only",3,False,.025,24,6,17,True),
        ("cleaner_AOD_0p015",3,False,.015,24,6,17,False),("looser_AOD_0p04",3,False,.04,24,6,17,False)]:
        r,p,ms,beta=fit(d,lag=lag,quadratic=quad,threshold=th,preonly=prior)
        sens.append(dict(setting=name,n_training_months=int(ms.sum()),nino_lag_months="" if lag is None else lag,
                quadratic_time=int(quad),max_AOD=th,baseline_months=pre,response_start=lo,response_end=hi,
                raw_contrast_degC=contrast(d["temperature"],t,EVENT,pre,lo,hi),background_contrast_degC=contrast(p,t,EVENT,pre,lo,hi),
                residual_contrast_degC=contrast(r,t,EVENT,pre,lo,hi),trough_lag_months=phase_summary(d,r)["residual_trough_center_lag"]))
    write("placebo_junes.csv",placebo);write("sensitivity.csv",sens)
    smres=rm5(res);base_res=float(res[base].mean())
    write("monthly.csv",(dict(month=ym(tt),relative_month=int(tt-EVENT),GISTEMP_degC=d["temperature"][i],
           Nino34_degC=d["nino"][i],AOD_550_global=d["aod"][i],AOD_550_north=d["nh"][i],AOD_550_south=d["sh"][i],
           primary_quiet_fit=int(training[i]),background_prediction_degC=pred[i],temperature_residual_degC=res[i],
           residual_minus_pre_degC=res[i]-base_res,five_month_residual_minus_pre_degC=smres[i]-base_res)
           for i,tt in enumerate(t)))
    main['raw_input_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(DATA.glob("*.txt"))}
    (OUT/"summary.json").write_text(json.dumps(main,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (OUT/"coefficients.json").write_text(json.dumps(b,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(main,indent=2))
    return main


if __name__=="__main__":run()
