"""Walk-forward monthly Niño-3.4 verification, NumPy + standard library only.

Time t is the last completed, available SST month. Pressure features end at t-1.
Training includes a row j only when the verifying observation at j+h <= t.
This is an experiment with retrospective indices, not a real-time forecast archive.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
MODELS=('climatology','persistence','damped','sst','sst_soi')
ALPHA=12.0

def idx(year,month):
    if not 1<=month<=12: raise ValueError('invalid month')
    return 12*year+month-1

def year_month(t):
    y,m=divmod(int(t),12)
    return y,m+1

def label(t):
    y,m=year_month(t)
    return f'{y:04d}-{m:02d}'

def load_series(path):
    rows={}
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            t=idx(int(r['year']),int(r['month']))
            if t in rows: raise ValueError(f'duplicate date {label(t)}')
            rows[t]=tuple(float(r[k]) if r[k].strip() else np.nan for k in ('nino34','soi'))
    first,last=min(rows),max(rows)
    a=np.full((last-first+1,2),np.nan)
    for t,v in rows.items():a[t-first]=v
    return np.arange(first,last+1),a[:,0],a[:,1]

def make_features(dates,sst,soi,soi_delay=1):
    """Features use information from t and earlier. No centered average or future interpolation."""
    if soi_delay<1: raise ValueError('SOI delay must be positive')
    def lag(a,k):
        result=np.full(len(a),np.nan)
        if k==0:return a.copy()
        result[k:]=a[:-k]
        return result
    # Month harmonics allow the slope for the current SST anomaly to vary by season.
    angle=2*np.pi*(dates%12)/12
    c,s=np.cos(angle),np.sin(angle)
    # Parameterization separates current level from two measures of recent tendency.
    x=np.column_stack([sst,sst-lag(sst,1),sst-lag(sst,3),c,s,sst*c,sst*s])
    # Last available SOI and the trailing 3-month mean (ending at that same date).
    last=lag(soi,soi_delay)
    avg=(last+lag(soi,soi_delay+1)+lag(soi,soi_delay+2))/3
    return x,np.column_stack([x,last,avg])

def fit_ridge(x,y,v,alpha=ALPHA):
    """Fit intercept and predictor scales only on the eligible training rows."""
    mu=x.mean(axis=0); sd=x.std(axis=0)
    sd=np.where(sd>1e-12,sd,1.0)
    z=(x-mu)/sd
    beta=np.linalg.solve(z.T@z+alpha*np.eye(z.shape[1]),z.T@(y-y.mean()))
    return float(y.mean()+((v-mu)/sd)@beta)

def forecast_at(dates,sst,features,i,h,window=0):
    """Return predictions and training provenance. Test target may be missing."""
    x,xa=features
    if h<1 or window<0:raise ValueError('invalid lead or training window')
    if i<h or not np.isfinite(xa[i]).all():return None
    # An observational label exactly at t is allowed because X_t is already available.
    lo=max(0,i-h-window+1) if window else 0
    js=np.arange(lo,i-h+1)
    js=js[np.isfinite(xa[js]).all(axis=1)&np.isfinite(sst[js+h])]
    jm=js[(dates[js]%12)==(dates[i]%12)]
    if len(jm)<15 or len(js)<180:return None
    past,future=sst[jm],sst[jm+h]
    meanp=np.mean(past); meanf=np.mean(future)
    denom=np.sum((past-meanp)**2)
    slope=float(np.clip(np.sum((past-meanp)*(future-meanf))/denom,0,1)) if denom>1e-14 else 0.
    pred=dict(climatology=float(meanf),persistence=float(sst[i]),
              damped=float(meanf+slope*(sst[i]-meanp)),
              sst=fit_ridge(x[js],sst[js+h],x[i]),
              sst_soi=fit_ridge(xa[js],sst[js+h],xa[i]))
    return pred,dict(train_n=len(js),season_train_n=len(jm),latest_train_target=label(dates[js[-1]+h]),
                     damped_slope=slope)

def walk(dates,sst,soi,start,end,horizons,window=0,soi_delay=1):
    f=make_features(dates,sst,soi,soi_delay)
    out=[]
    for i in np.flatnonzero((dates>=start)&(dates<=end)):
        for h in horizons:
            if i+h>=len(sst) or not np.isfinite(sst[i+h]):continue
            r=forecast_at(dates,sst,f,i,h,window)
            if r is None:continue
            p,meta=r
            out.append(dict(origin=label(dates[i]),target=label(dates[i+h]),lead=h,
                            actual=float(sst[i+h]),**p,**meta))
    return out

def corr(a,b):
    return float(np.corrcoef(a,b)[0,1]) if min(a.std(),b.std())>1e-12 else None

def scores(rows):
    y=np.array([r['actual'] for r in rows])
    clim=np.array([r['climatology'] for r in rows])
    cmse=np.mean((clim-y)**2)
    result=[]
    for m in MODELS:
        pred=np.array([r[m] for r in rows]); e=pred-y; mse=np.mean(e**2)
        result.append(dict(model=m,n=len(y),rmse=float(np.sqrt(mse)),
                           mae=float(np.mean(np.abs(e))),bias=float(np.mean(e)),
                           correlation=corr(pred,y),mse_skill_vs_climatology=float(1-mse/cmse) if cmse>0 else None))
    return result

def boot_index(n,block,B,seed):
    """Resample circularly in consecutive origin-year blocks, not IID issue months."""
    rng=np.random.default_rng(seed)
    starts=rng.integers(0,n,size=(B,math.ceil(n/block)))
    return (starts[:,:,None]+np.arange(block)[None,None,:]).reshape(B,-1)[:,:n]%n

def contrast(rows,a,b,block=3,B=4000,seed=7701):
    ys=sorted({int(r['origin'][:4]) for r in rows})
    if np.any(np.diff(ys)!=1):raise ValueError('discontinuous validation years')
    bins={year:[] for year in ys}
    for r in rows:bins[int(r['origin'][:4])].append(r)
    s=np.array([[sum((r[m]-r['actual'])**2 for r in bins[y]) for y in ys] for m in (a,b)])
    n=np.array([len(bins[y]) for y in ys])
    draw=boot_index(len(ys),block,B,seed)
    bs=(np.sqrt(s[0,draw].sum(axis=1)/n[draw].sum(axis=1))
        -np.sqrt(s[1,draw].sum(axis=1)/n[draw].sum(axis=1)))
    diff=float(np.sqrt(s[0].sum()/n.sum())-np.sqrt(s[1].sum()/n.sum()))
    return dict(left=a,right=b,diff_rmse=diff,lo=float(np.quantile(bs,.025)),
                hi=float(np.quantile(bs,.975)),n_years=len(ys),block_years=block,draws=B)

def export_csv(file,rows):
    with file.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def summarize(raw):
    agg=[];monthly=[];season=[];interval=[];era=[]
    for h in sorted({r['lead'] for r in raw}):
        sub=[r for r in raw if r['lead']==h]
        agg.extend(dict(lead=h,**v) for v in scores(sub))
        for a,b in [('sst_soi','sst'),('sst_soi','damped'),('sst_soi','persistence'),('sst','damped')]:
            interval.append(dict(lead=h,**contrast(sub,a,b)))
        for mo in range(1,13):
            s=[r for r in sub if int(r['origin'][5:])==mo]
            monthly.extend(dict(lead=h,origin_month=mo,target_month=(mo+h-1)%12+1,**v) for v in scores(s))
        seasons={'DJF':{12,1,2},'MAM':{3,4,5},'JJA':{6,7,8},'SON':{9,10,11}}
        for name,mos in seasons.items():
            s=[r for r in sub if int(r['origin'][5:]) in mos]
            season.extend(dict(lead=h,origin_season=name,**v) for v in scores(s))
        for name,start,end in [('1991-2007',1991,2007),('2008-latest',2008,9999)]:
            s=[r for r in sub if start<=int(r['origin'][:4])<=end]
            if s:era.extend(dict(lead=h,origin_period=name,**v) for v in scores(s))
    return agg,monthly,season,interval,era

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=ROOT/'data'/'indices.csv')
    ap.add_argument('--out',type=Path,default=ROOT/'results')
    ap.add_argument('--skip-robustness',action='store_true')
    args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    dates,sst,soi=load_series(args.data)
    # Preselect common origins across leads and a verification endpoint, so that
    # every calendar month has equal weight. Ignore partial/in-progress years.
    end_data=dates[np.flatnonzero(np.isfinite(sst))[-1]]
    yr,mo=year_month(min(end_data,idx(2025,12)))
    end=idx(yr-(1 if mo==12 else 2),12)
    start=idx(1991,1); hs=range(1,13)
    raw=walk(dates,sst,soi,start,end,hs)
    expected=(end-start+1)*len(hs)
    if len(raw)!=expected:raise ValueError(f'incomplete common verification sample: {len(raw)} of {expected} rows')
    agg,monthly,season,interval,era=summarize(raw)
    for fname,rec in [('hindcasts',raw),('skill',agg),('by_origin_month',monthly),('by_origin_season',season),
                      ('paired_intervals',interval),('by_era',era)]:
        export_csv(args.out/(fname+'.csv'),rec)
    robust=[]
    if not args.skip_robustness:
        for name,window,delay in [('window_20y',240,1),('soi_delay_2',0,2)]:
            run=walk(dates,sst,soi,start,end,[1,3,6,9,12],window,delay)
            for h in [1,3,6,9,12]:
                s=[r for r in run if r['lead']==h]
                if len(s)!=end-start+1:raise ValueError('robustness sample changed')
                robust.extend(dict(setting=name,lead=h,**v) for v in scores(s))
        export_csv(args.out/'robustness.csv',robust)
    meta=dict(data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),numpy=np.__version__,
              origin_start=label(start),origin_end=label(end),evaluation_target_last=label(end+12),
              n_origins=end-start+1,n_hindcast_rows=len(raw),ridge_alpha=ALPHA,
              models=list(MODELS),soi_last_data_offset=-1,min_training_origin_months=15,
              bootstrap='paired circular blocks of 3 consecutive origin years; 4000 resamples; pointwise intervals')
    (args.out/'run.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    from plot_skill import draw
    draw(agg,monthly,args.out)
    from seasonal import seasonal_check
    seasonal_check(raw,args.out)
    print(json.dumps(meta,indent=2))

if __name__=='__main__':main()
