"""Two QBO disruptions evaluated against disjoint pre-event calibration years."""
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from study import read,stamp,write
REF=[((2016-1976)*12+1,"2016"),((2019-1976)*12+11,"2019/20")]
SHA="f165d6235ba243233c6b80242a5e515c6be2764f5ef98dc5f054f51c9c2c3b50"

def scores(w):
    t=np.arange(len(w));train=w[:288]; mu=train.mean(0);sd=train.std(0);z=(w-mu)/sd
    _,s,v=np.linalg.svd(z[:288],full_matrices=False);P=v[:2].T@v[:2]
    eof=np.sqrt(np.mean((z-z@P)**2,axis=1))
    monthly=np.array([train[np.arange(288)%12==m].mean(0) for m in range(12)])
    clim=np.sqrt(np.mean(((w-monthly[t%12])/sd)**2,axis=1))
    return {"two_eof_shape":eof,"monthly_climatology":clim},s[:2]**2/s.dot(s)

def intervals(bits):
    r=[]; left=None
    for t,k in enumerate(list(bits)+[False]):
        if k and left is None:left=t
        if not k and left is not None:r.append((left,t-1));left=None
    return r

def alerts(s,th):
    above=s>th
    return np.r_[False,above[1:]&above[:-1]]

def run():
    if hashlib.sha256((HERE/"PROTOCOL.md").read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=SHA:raise ValueError("Protocol mismatch")
    w,q,_=read(); score,var=scores(w)
    test_start=(2015-1976)*12
    lab=lambda t:next((k for j,k in REF if j<=t<j+6),"")
    rec=[]; summary=[];events=[];detect=[]
    for model,s in score.items():
        threshold=float(np.quantile(s[288:test_start],.95))
        signal=alerts(s,threshold)
        # Group on the whole chronology and retain test starts, preserving right/left-boundary continuity.
        runs=[(a,b) for a,b in intervals(signal) if b>=test_start]
        wins=[k for j,k in REF if any(j<=a<j+6 for a,b in runs)]
        for i in range(600):
            rec.append(dict(model=model,month=stamp(i),partition="fit" if i<288 else "calibrate" if i<test_start else "test",
                reference_window=lab(i),score=s[i],threshold=threshold,above=int(s[i]>threshold),alert=int(signal[i])))
        for a,b in runs:
            events.append(dict(model=model,alert_start=stamp(a),alert_end=stamp(b),duration=b-a+1,
                               reference_at_alert_start=lab(a) or "outside",any_overlap=int(any(lab(x) for x in range(a,b+1)))))
        for j,k in REF:
            starts=[a for a,b in runs if j<=a<j+6]
            detect.append(dict(model=model,event=k,window_start=stamp(j),window_end=stamp(j+5),
               first_alert_start=stamp(starts[0]) if starts else "",lag_months=starts[0]-j if starts else "",
               alert_months_in_window=int(signal[j:j+6].sum()),max_score=float(s[j:j+6].max())))
        inside=np.array([bool(lab(i)) for i in range(test_start,600)])
        ins=signal[test_start:]
        summary.append(dict(model=model,threshold=threshold,calibration_months=test_start-288,
            test_months=len(ins),window_months=int(inside.sum()),outside_months=int((~inside).sum()),
            alert_months_inside=int(ins[inside].sum()),alert_months_outside=int(ins[~inside].sum()),
            outside_alert_month_fraction=float(ins[~inside].mean()),test_alarm_runs=len(runs),
            outside_alarm_starts=sum(lab(a)=="" for a,b in runs),reference_events_detected=len(wins),
            reference_events=2,calibration_alert_months=int(signal[288:test_start].sum())))
    o=HERE/"results";o.mkdir(exist_ok=True)
    write(o/"monthly_scores.csv",rec);write(o/"alarm_runs.csv",events);write(o/"summary.csv",summary);write(o/"event_windows.csv",detect)
    rr=[]
    with (HERE.parent/"results"/"forecasts.csv").open(encoding="utf-8") as f:
        forecast=[r for r in csv.DictReader(f) if r["lead"]=="3" and r["target"]>="2015-01"]
    for subset in ("2016","2019/20","both_windows","outside"):
        raw=[r for i,r in enumerate(forecast,test_start) if (lab(i)==subset if subset not in ("both_windows","outside") else (bool(lab(i)) if subset=="both_windows" else not lab(i)))]
        for m in ("lower_ar","lower_plus_upper"):
            residual=[float(r[m])-float(r["observed50_ms"]) for r in raw]
            rr.append(dict(subset=subset,model=m,months=len(raw),rmse_ms=float(np.mean(np.square(residual))**.5)))
    write(o/"independent_forecast_errors.csv",rr)
    (o/"metadata.json").write_text(json.dumps(dict(protocol_sha256=SHA,fit="1976–1999",calibration="2000–2014",
            test="2015–2025",eof1_variance_fraction=var[0],eof2_variance_fraction=var[1],
            sampling_flags_test_nonblank=int(np.sum(q[test_start:]!=""))),indent=2)+"\n",encoding="utf-8")
    print(summary);print(detect)

if __name__=="__main__":run()
