"""Additional physical check using RSS monthly microwave layer anomalies, version 4.0."""
import csv
import json
import numpy as np
from study import DATA, OUT, EVENT, read, fit, window, contrast, write, ym, rm5


def load_rss(channel):
    rows=(DATA/f"RSS_{channel}.txt").read_text(encoding="utf-8").splitlines()
    a={}
    for row in rows[2:]:
        vals=row.split()
        if not vals:continue
        assert len(vals)==11
        y,m=map(int,vals[:2]);k=y*12+m-1
        assert 1<=m<=12 and k not in a
        x=list(map(float,vals[2:4]))
        assert np.all(np.isfinite(x)) and max(abs(v) for v in x)<10
        a[k]=x
    assert set(a)==set(range(1979*12,2012*12))
    return np.array([a[k] for k in sorted(a)])


def run():
    d=read(); subset=d["t"]>=1979*12
    d={k:v[subset] for k,v in d.items()}
    t=d["t"];base=window(t,EVENT,-24,-1);post=window(t,EVENT,6,17)
    cols={"surface_global":d["temperature"].copy()}
    for channel in ("TLT","TLS"):
        a=load_rss(channel)
        cols[channel+"_near_global"]=a[:,0]
        cols[channel+"_20S_20N"]=a[:,1]
    report=[];index={}
    for k,series in cols.items():
        temp={**d,"temperature":series}
        resid,pred,train,beta=fit(temp)
        raw=contrast(series,t); adj=contrast(resid,t)
        report.append(dict(series=k,baseline_mean=float(series[base].mean()),post_mean=float(series[post].mean()),
            raw_change_degC=raw,adjusted_change_degC=adj,n_quiet_fit_months=int(train.sum()),
            fitted_enso_slope=beta["nino_coefficient"],fitted_decadal_trend=beta["trend_degC_per_decade"]))
        index[k+"_raw_from_baseline"]=series-series[base].mean()
        index[k+"_residual_from_baseline"]=resid-resid[base].mean()
        index[k+"_smoothed_residual"]=rm5(index[k+"_residual_from_baseline"])
    write("satellite_layer_comparison.csv",report)
    write("satellite_profiles.csv",(dict(month=ym(tt),relative_month=int(tt-EVENT),**{k:v[i] for k,v in index.items()}) for i,tt in enumerate(t)))
    return report


if __name__=="__main__":print(json.dumps(run(),indent=2))
