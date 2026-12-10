"""Compare KIT's 14-level Singapore profile table with the seven-level long series."""
import csv
import numpy as np
from study import ROOT,PRESS,read,events,pair,write

LEVELS=(10,12,15,20,25,30,35,40,45,50,60,70,80,90)

def profile():
    x=np.full((39*12,len(LEVELS)),np.nan)
    for path in sorted((ROOT/"data").glob("profile_*.csv")):
        with path.open(encoding="utf-8") as f:
            for r in csv.reader(f):
                if r[0]=="year": continue
                y,p=map(int,r[:2]); i=(y-1987)*12; j=LEVELS.index(p)
                if np.isfinite(x[i,j]): raise ValueError(f"Duplicate pressure/year {p} {y}")
                x[i:i+12,j]=np.array(r[2:],float)*.1
    if not np.isfinite(x).all() or abs(x).max()>70:raise ValueError("Input has gaps or invalid winds")
    return x

def main():
    hi=profile();long,_,_=read();long=long[132:] # start January 1987
    audits=[];rows=[];adj=[]
    for j,p in enumerate(PRESS):
        a=hi[:,LEVELS.index(p)];b=long[:,j]
        audits.append(dict(hpa=p,months=len(a),numerically_identical=int(np.sum(abs(a-b)<1e-8)),
            rms_difference_ms=np.sqrt(np.mean((a-b)**2)),max_abs_difference_ms=np.max(abs(a-b)),
            correlation=np.corrcoef(a,b)[0,1]))
    for family,ps,w in [("profile_14levels",LEVELS,hi),("long_7levels",PRESS,long)]:
        for upper,lower in ([(30,p) for p in (35,40,45,50)]+[(35,40),(40,45),(45,50)] if family=="profile_14levels" else [(30,40),(30,50)]):
            for s in (1,-1):
                l=[i for i,k in events(w[:,ps.index(upper)]) if k==s]
                r=[i for i,k in events(w[:,ps.index(lower)]) if k==s]
                m=pair(l,r);v=[b-a for a,b in m]
                rows.append(dict(product=family,from_hpa=upper,to_hpa=lower,phase="westerly" if s==1 else "easterly",
                        n_pairs=len(v),mean_lag_months=np.mean(v),median=np.median(v),min=min(v),max=max(v)))
    for j,p in enumerate(LEVELS):
        for i in range(len(hi)):
            adj.append(dict(year=1987+i//12,month=i%12+1,hpa=p,wind_ms=round(hi[i,j],1)))
    out=ROOT/"results";write(out/"profile_product_agreement.csv",audits)
    write(out/"profile_sublevels.csv",rows);write(out/"profile_monthly.csv",adj)
    print("468 months x 14 levels. Overlapping-level agreement and 30–50 hPa sublayer estimates saved.")

if __name__=="__main__": main()
