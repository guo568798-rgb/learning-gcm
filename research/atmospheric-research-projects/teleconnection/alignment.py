"""Frozen sensitivity diagnostic: rotate the full winter index and refit each origin.

The synthetic rotations intentionally destroy real-time alignment. Only offset=0
represents a physically usable prediction. Rank is descriptive under a
stationarity assumption, not an operational score or universally exact p-value.
"""
from pathlib import Path
import numpy as np
import hindcast as hc


def main():
    stations,winter,_=hc.load_inputs(hc.ROOT/"data")
    years=list(hc.YEARS)
    x=np.array([winter[y] for y in years])
    scores=[]
    for offset in range(len(years)):
        shifted=dict(zip(years,np.roll(x,offset)))
        for loc,s in stations.items():
            for target in hc.PRIMARY:
                d=[hc.predict_one(s,shifted,y,target,[t for t in s if t<y]) for y in range(1980,2008)]
                e=np.array([[r[m]-r["observed_days"] for r in d] for m in ("trend","trend_djf")])
                gains=np.sqrt(np.mean(e*e,axis=1))
                scores.append(dict(station=loc,target=target,rotation_years=offset,
                                   rmse_improvement_days=float(gains[0]-gains[1])))
    summary=[]
    for loc in stations:
        for target in hc.PRIMARY:
            r=[a for a in scores if a["station"]==loc and a["target"]==target]
            actual=r[0]["rmse_improvement_days"]
            null=np.array([a["rmse_improvement_days"] for a in r[1:]])
            summary.append(dict(station=loc,target=target,aligned_improvement=actual,n_nonzero_shifts=len(null),
                                nonzero_shifts_at_least_as_good=int(sum(null>=actual)),
                                rank_of_aligned_descending=1+int(sum(null>=actual)),
                                shifted_median=float(np.median(null)),
                                shifted_5pct=float(np.quantile(null,.05)),shifted_95pct=float(np.quantile(null,.95))))
    out=hc.ROOT/"results"
    out.mkdir(exist_ok=True)
    hc.writecsv(out/"alignment_rotations.csv",scores)
    hc.writecsv(out/"alignment_summary.csv",summary)
    for s in summary: print(s)


if __name__=="__main__": main()
