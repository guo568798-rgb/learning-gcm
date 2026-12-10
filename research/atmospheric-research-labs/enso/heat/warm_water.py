"""Out-of-sample hindcasts with equatorial Pacific warm water volume. NumPy only.

Run: python heat/warm_water.py
All leads count months from the final Niño/SOI observation, not forecast issue date.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
START=1980
LEADS=(1,3,6,9,12)
MODELS=("persistence","sst","sst_soi","sst_heat","sst_soi_heat")
LAM=12.0  # sum of squared residuals + 12*sum of squared standardized slopes

def ym(index):
    return START+index//12,index%12+1

def key(index):
    y,m=ym(index)
    return f"{y:04d}-{m:02d}"

def contains_spring(t,h):
    """A single calendar year's entire March-May is inside (t,t+h]."""
    months=[ym(j) for j in range(t+1,t+h+1)]
    return any(all((y,m) in months for m in (3,4,5)) for y,_ in months)

def load_data():
    path=HERE/'wwv.dat'
    if hashlib.sha256(path.read_bytes()).hexdigest()!='97bb0e3aeccadfba071c2785a24cbe03a8b0c50be3ef7fae038dcb37b386e652':
        raise ValueError("WWV snapshot checksum mismatch")
    indices={}
    with (HERE.parent/'data'/'indices.csv').open(encoding='utf-8',newline='') as f:
        for row in csv.DictReader(f):
            if row['nino34'] and row['soi']:
                indices[int(row['year']),int(row['month'])]=(float(row['nino34']),float(row['soi']))
    data=[]
    for line in path.read_text(encoding='ascii').splitlines()[5:]:
        if not line.strip():
            continue
        d,volume,anomaly=line.split()
        month=(int(d[:4]),int(d[4:]))
        if month!=ym(len(data)):
            raise ValueError(f"Missing/out of order data at {month!r}")
        if not (1e15<float(volume)<4e15) or not np.isfinite(float(anomaly)):
            raise ValueError(f"Invalid volume at {month!r}")
        data.append((*indices[month],float(volume)/1e14))
    return np.array(data)

def month_baseline(s):
    if len(s)<24:
        raise ValueError("Insufficient data for monthly baseline")
    return np.array([s[i::12].mean() for i in range(12)])

def asof_design(data,t,heatlag):
    # SST and SOI at t are assumed released. Heat must be available by t-heatlag.
    # Construct *only* from permitted observations, even when called on a long array.
    si=data[:t+1,0]
    atm=data[:t+1,1]
    water=data[:t+1-heatlag,2]
    climate=month_baseline(si)
    def center(s,clim):
        return s-clim[np.arange(len(s))%12]
    x=center(si,climate)
    s=center(atm,month_baseline(atm))
    w=center(water,month_baseline(water))
    # All models share all training origins, even when one uses fewer lags.
    j=np.arange(12,t+1)
    phase=2*np.pi*(j%12)/12
    co=np.cos(phase); sn=np.sin(phase)
    def avg(z,ix,first,last):
        return np.column_stack([z[ix-h] for h in range(first,last+1)]).mean(axis=1)
    level=x[j]; change=level-avg(x,j,1,3)
    ar=np.column_stack([co,sn,level,change,avg(x,j,4,6),avg(x,j,7,11),
                        level*co,level*sn,change*co,change*sn])
    def extra(z,idx):
        recent=avg(z,idx,0,2)
        return np.column_stack([recent,avg(z,idx,3,5),recent*co,recent*sn])
    so=extra(s,j); heat=extra(w,j-heatlag)
    return j,climate,x,{'sst':ar,'sst_soi':np.column_stack([ar,so]),
                        'sst_heat':np.column_stack([ar,heat]),
                        'sst_soi_heat':np.column_stack([ar,so,heat])}

def ridge(train,y,issue):
    """Fit scaling and unpenalized intercept on the training rows only."""
    mu=train.mean(axis=0); sig=train.std(axis=0)
    sig=np.where(sig<1e-10,1.,sig)
    z=(train-mu)/sig
    b=np.linalg.solve(z.T@z+LAM*np.eye(z.shape[1]),z.T@(y-y.mean()))
    return float(y.mean()+(issue-mu)/sig@b)

def at_origin(data,t,lag,leads=LEADS):
    j,clim,x,design=asof_design(data,t,lag)
    outputs={}
    for h in leads:
        keep=j+h<=t  # target must already be known when fitting
        yt=x[j[keep]+h]
        base=clim[(t+h)%12]
        it={'persistence':float(data[t,0])}
        for name,mat in design.items():
            it[name]=ridge(mat[keep],yt,mat[-1])+base
        outputs[h]=it
    return outputs

def hindcast(data,first=2000,last=2024):
    rows=[]
    for t in range((first-START)*12,(last+1-START)*12):
        for lag in (0,1,2):
            allfc=at_origin(data,t,lag)
            for h,values in allfc.items():
                rows.append(dict(origin=key(t),target=key(t+h),year=ym(t)[0],lead=h,
                                heat_delay=lag,spans_mar_may=int(contains_spring(t,h)),
                                obs=float(data[t+h,0]),**values))
    return rows

def subset(rows,label):
    if label=='all':return rows
    if label=='2000-2011':return [r for r in rows if r['year']<=2011]
    if label=='2012-2024':return [r for r in rows if r['year']>=2012]
    return [r for r in rows if r['spans_mar_may']==int(label=='spans_spring')]

def scores(rows):
    y=np.array([r['obs'] for r in rows])
    return {m:float(np.sqrt(np.mean((np.array([r[m] for r in rows])-y)**2))) for m in MODELS}

def interval(rows,block=3,ndraw=4000,left='sst_soi',right='sst_soi_heat'):
    # Compare paired errors. Sample contiguous circular blocks of complete origin
    # years, retaining every included month within the corresponding year.
    years=sorted({r['year'] for r in rows})
    yr=np.array([r['year'] for r in rows]); n=len(years)
    y=np.array([r['obs'] for r in rows])
    squared=np.array([(np.array([r[m] for r in rows])-y)**2 for m in (left,right)])
    ss=np.array([squared[:,yr==k].sum(axis=1) for k in years])
    ns=np.array([(yr==k).sum() for k in years]); rng=np.random.default_rng(120231)
    starts=rng.integers(n,size=(ndraw,(n+block-1)//block))
    idx=((starts[:,:,None]+np.arange(block))%n).reshape(ndraw,-1)[:,:n]
    vals=np.sqrt(ss[idx].sum(axis=1)/ns[idx].sum(axis=1)[:,None])
    delta=vals[:,0]-vals[:,1]
    return [float(q) for q in np.quantile(delta,[.025,.975])]

def summarize(rows):
    result=[]
    for h in LEADS:
        for lag in (0,1,2):
            pool=[r for r in rows if r['lead']==h and r['heat_delay']==lag]
            labels=['all']
            if h==6 and lag==1:
                labels+=['spans_spring','other_months','2000-2011','2012-2024']
            for label in labels:
                group=subset(pool,label)
                ms=scores(group)
                d=ms['sst_soi']-ms['sst_soi_heat']
                lo,hi=interval(group)
                result.append(dict(lead=h,heat_delay=lag,subset=label,n=len(group),**ms,
                                   gain_C=d,lower_C=lo,upper_C=hi))
    return result

def csvout(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def plot(results,path):
    width,height=700,295
    pool=[r for r in results if r['subset']=='all' and r['heat_delay']==1]
    series=[('persistence','Persistence','#777','6,4'),('sst_soi','SST + SOI','#bc4b20',''),
            ('sst_soi_heat','SST + SOI + WWV','#08765c','')]
    xmax=12; ymax=np.ceil(max(r[n] for n,*_ in series for r in pool)*5)/5
    def px(h):return 78+(h-1)/11*570
    def py(y):return 246-y/ymax*194
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="RMSE by forecast lead"><rect width="700" height="295" fill="white"/><g font-family="Arial,sans-serif" fill="#223630">']
    for y in np.arange(0,ymax+.001,.2):
        parts.append(f'<path d="M78 {py(y):.1f}H648" stroke="#d7dfdc"/><text x="69" y="{py(y)+4:.1f}" text-anchor="end" font-size="13">{y:.1f}</text>')
    for i,(model,label,color,dash) in enumerate(series):
        xy=' '.join(f'{px(r["lead"]):.1f},{py(r[model]):.1f}' for r in pool)
        style=f' stroke-dasharray="{dash}"' if dash else ''
        parts.append(f'<polyline points="{xy}" fill="none" stroke="{color}" stroke-width="3"{style}/>')
        for r in pool:parts.append(f'<circle r="3" cx="{px(r["lead"])}" cy="{py(r[model])}" fill="{color}"/>')
        dx=(120,275,430)[i]
        parts.append(f'<line x1="{dx}" y1="20" x2="{dx+25}" y2="20" stroke="{color}" stroke-width="3"{style}/><text x="{dx+31}" y="25" font-size="14">{label}</text>')
    for h in LEADS:parts.append(f'<text x="{px(h)}" y="264" text-anchor="middle" font-size="13">{h}</text>')
    parts.append('<text x="365" y="286" text-anchor="middle" font-size="14">Lead from last SST observation (months)</text><text x="11" y="41" font-size="14">RMSE (°C)</text></g></svg>')
    path.write_text(''.join(parts),encoding='utf-8')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,default=HERE/'results')
    args=parser.parse_args(); args.out.mkdir(exist_ok=True,parents=True)
    data=load_data();rows=hindcast(data);res=summarize(rows)
    csvout(args.out/'hindcasts.csv',rows);csvout(args.out/'skill.csv',res)
    primary=[r for r in rows if r['heat_delay']==1 and r['lead']==6]
    cis={str(block):interval(primary,block) for block in (2,3,5)}
    (args.out/'block_sensitivity.json').write_text(json.dumps(cis,indent=2)+'\n',encoding='utf-8')
    # Simple empirical lagged correlation can coexist with zero incremental skill.
    # Use the published WWV anomaly for this descriptive statistic only.
    published=np.array([float(l.split()[2]) for l in (HERE/'wwv.dat').read_text(encoding='ascii').splitlines()[5:]])
    tlist=np.array([(int(r['origin'][:4])-START)*12+int(r['origin'][-2:])-1 for r in primary])
    before=published[tlist-1]; truth=np.array([r['obs'] for r in primary])
    residual=truth-np.array([r['sst_soi'] for r in primary])
    sm=scores(primary)
    comparison=dict(correlation_WWVlag1_with_target6=float(np.corrcoef(before,truth)[0,1]),
                    correlation_WWVlag1_with_sst_soi_error6=float(np.corrcoef(before,residual)[0,1]),
                    sst_only_vs_sst_heat_gain_C=sm['sst']-sm['sst_heat'],
                    sst_only_vs_sst_heat_interval_C=interval(primary,left='sst',right='sst_heat'))
    (args.out/'six_month_diagnostics.json').write_text(json.dumps(comparison,indent=2)+'\n',encoding='utf-8')
    plot(res,args.out/'skill.svg')
    print("WWV coverage",key(0),key(len(data)-1))
    for r in res:
        if r['heat_delay']==1: print(r['lead'],r['subset'],r['n'],*(f"{r[k]:.4f}" for k in ('sst_soi','sst_soi_heat','gain_C','lower_C','upper_C')))

if __name__=='__main__':
    main()
