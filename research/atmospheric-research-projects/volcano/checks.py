"""Independent arithmetic and sensitivity diagnostics for the event study."""
import hashlib
import json
from statistics import mean
import numpy as np
from study import DATA,OUT,EVENT,read,rows,fit,quiet,design,window,contrast,placebo_anchors,write,ym


def blocked_validation(d):
    t=d["t"]; out=[]
    for b0,b1 in [(1955,1964),(1965,1974),(1975,1984),(1985,1994),(1995,2004),(2005,2010)]:
        for lag in [None,3]:
            X,names=design(d,lag)
            eligible=(t>=1955*12)&(t<2011*12)&quiet(d)&~window(t,EVENT,-24,36)&np.isfinite(X).all(axis=1)
            test=eligible&(t>=b0*12)&(t<(b1+1)*12)
            tr=eligible&~test
            beta=np.linalg.lstsq(X[tr],d["temperature"][tr],rcond=None)[0]
            residual=d["temperature"][test]-X[test]@beta
            out.append(dict(first_year=b0,last_year=b1,model="trend_month" if lag is None else "trend_month_ENSO3",
              n_held=int(test.sum()),n_fit=int(tr.sum()),squared_error_sum_degC2=float(residual@residual),
              rmse_degC=float(np.sqrt(np.mean(residual**2)))))
    return out


def run():
    d=read(); t=d["t"]
    # Aggregate different, independently printed entries in the NASA table.
    annual=[]
    for r in rows(DATA/"GISTEMP.txt"):
        y=int(r[0]); expected=int(r[13])*.01
        computed=mean(int(v) for v in r[1:13])*.01
        annual.append(abs(expected-computed))
    assert max(annual)<.011
    # Direct native-unit July–June / calendar arithmetic without NumPy contrasts.
    a={};b={}
    for r in rows(DATA/"GISTEMP.txt"):
        y=int(r[0])
        for i,s in enumerate(r[1:13]):
            k=f"{y}-{i+1:02d}"
            if "1989-06"<=k<="1991-05":a[k]=int(s)
            if "1991-12"<=k<="1992-11":b[k]=int(s)
    assert len(a)==24 and len(b)==12
    alternate=(mean(b.values())-mean(a.values()))/100
    assert abs(alternate-contrast(d["temperature"],t))<1e-12
    validation=blocked_validation(d);write("quiet_block_validation.csv",validation)
    rms={}
    for m in ("trend_month","trend_month_ENSO3"):
        parts=[r for r in validation if r["model"]==m]
        rms[m]=float(np.sqrt(sum(r["squared_error_sum_degC2"] for r in parts)/sum(r["n_held"] for r in parts)))
    # Non-overlapping months in placebo windows; independence is not assumed.
    anchors=placebo_anchors(d); kept=[]
    for a0 in anchors:
        if not kept or a0-kept[-1]>48:kept.append(a0)
    # Match only pre-event ENSO to avoid selecting on the outcome.
    features=lambda c:[d["nino"][window(t,c,-12,-1)].mean(),d["nino"][window(t,c,-3,-1)].mean()]
    values=np.array([features(c) for c in anchors]);z=(values-features(EVENT))/values.std(axis=0,ddof=1)
    dist=np.linalg.norm(z,axis=1);order=np.argsort(dist);records=[]
    for rank,j in enumerate(order,start=1):
        c=anchors[j];r,_,_,_=fit(d,anchor=c)
        records.append(dict(june=ym(c),pre_ENSO_distance=float(dist[j]),match_rank=rank,pre12_Nino34=values[j,0],pre3_Nino34=values[j,1],
          nonoverlap_earliest=int(c in kept),raw_contrast_degC=contrast(d["temperature"],t,c),adjusted_contrast_degC=contrast(r,t,c)))
    write("placebo_sensitivity.csv",records)
    q=[r["adjusted_contrast_degC"] for r in records[:5]]
    h=[r["adjusted_contrast_degC"] for r in records if r["nonoverlap_earliest"]]
    result={"NASA_annual_crosscheck_years":len(annual),"max_difference_monthly_mean_to_printed_annual_degC":max(annual),
       "independent_integer_unit_raw_contrast_degC":alternate,"heldout_quiet_RMSE_degC":rms,
       "nonoverlap_placebo_years":[ym(v) for v in kept],"nonoverlap_placebo_range_degC":[min(h),max(h)],
       "five_nearest_pre_ENSO_years":[r["june"] for r in records[:5]],"five_nearest_adjusted_range_degC":[min(q),max(q)],
       "actual_pre_ENSO_12mo_3mo":features(EVENT)}
    (OUT/"audit.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2));return result


if __name__=="__main__":run()
