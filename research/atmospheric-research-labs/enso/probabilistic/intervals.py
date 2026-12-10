"""Sequential empirical predictive distributions for observed monthly Niño-3.4.

At issue t, calibrate using only past, out-of-sample forecasts whose observed
target month is no later than t. Compare pooled vs season-stratified residuals.
"""
from pathlib import Path
import argparse,csv,sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from hindcast import boot_index,export_csv
MODELS=('damped','sst_soi')
SEASONS=('DJF','MAM','JJA','SON')
LEADS=(1,3,6,9,12)
ALPHA=.20

def season(m):return SEASONS[(m%12)//3]

def empirical(point,residuals):
    residuals=np.asarray(residuals,dtype=float)
    if len(residuals)<20:raise ValueError('insufficient calibration history')
    low,high=np.quantile(residuals,[ALPHA/2,1-ALPHA/2],method='linear')+point
    # Probability that the future monthly index reaches +0.5°C, not an ENSO event declaration.
    prob=(np.sum(point+residuals>=.5)+.5)/(len(residuals)+1)
    return float(low),float(high),float(prob)

def metrics(y,low,high,p):
    if high<low or not (0<=p<=1):raise ValueError('invalid forecast distribution')
    width=high-low
    return dict(covered=int(low<=y<=high),width=width,
                interval_score=float(width+(2/ALPHA)*(max(low-y,0)+max(y-high,0))),
                event=int(y>=.5),brier=float((p-int(y>=.5))**2))

def sequential(raw,leads=LEADS,start='2005-01'):
    out=[]
    for h in leads:
        usable=sorted((r for r in raw if int(r['lead'])==h),key=lambda r:r['origin'])
        origins=np.array([r['origin'] for r in usable])
        targets=np.array([r['target'] for r in usable])
        seasons=np.array([season(int(d[5:])) for d in origins])
        obs=np.array([float(r['actual']) for r in usable])
        for model in MODELS:
            points=np.array([float(r[model]) for r in usable])
            residuals=obs-points
            for i in np.flatnonzero(origins>=start):
                for pool in ('all','season'):
                    eligible=targets<=origins[i]
                    if pool=='season':eligible &=seasons==seasons[i]
                    count=int(eligible.sum())
                    lo,hi,p=empirical(points[i],residuals[eligible])
                    out.append(dict(origin=origins[i],target=targets[i],lead=h,origin_season=seasons[i],
                                    model=model,pool=pool,actual=obs[i],point=points[i],lower80=lo,
                                    upper80=hi,p_warm=p,calibration_n=count,
                                    latest_calibration_target=targets[eligible][-1],
                                    **metrics(obs[i],lo,hi,p)))
    return out

def summary(x):
    metrics=('covered','width','interval_score','brier')
    return {**{k:float(np.mean([r[k] for r in x])) for k in metrics},'n':len(x)}

def yr_means(x,k,years):
    lookup={y:[] for y in years}
    for r in x:lookup[int(r['origin'][:4])].append(r[k])
    if len(set(map(len,lookup.values())))!=1:raise ValueError('unbalanced year groups')
    return np.array([np.mean(lookup[y]) for y in years])

def ci(y,draw):return [float(i) for i in np.quantile(y[draw].mean(axis=1),[.025,.975])]

def diagnose(rows):
    scores=[];seasonal=[];pairs=[];reliability=[]
    yrs=sorted({int(r['origin'][:4]) for r in rows})
    draw=boot_index(len(yrs),3,4000,8206)
    for h in sorted(set(r['lead'] for r in rows)):
        sample=[r for r in rows if r['lead']==h]
        for model in MODELS:
            for pool in ('all','season'):
                sub=[r for r in sample if r['model']==model and r['pool']==pool]
                out=summary(sub)
                lo,hi=ci(yr_means(sub,'covered',yrs),draw)
                scores.append(dict(lead=h,model=model,pool=pool,**out,coverage_lo=lo,coverage_hi=hi))
                for name in SEASONS:
                    grp=[r for r in sub if r['origin_season']==name]
                    seasonal.append(dict(lead=h,model=model,pool=pool,origin_season=name,**summary(grp)))
                for i in range(5):
                    a=i/5;b=(i+1)/5
                    part=[r for r in sub if a<=r['p_warm']<b or (i==4 and r['p_warm']==1)]
                    reliability.append(dict(lead=h,model=model,pool=pool,bin_low=a,bin_high=b,n=len(part),
                        mean_probability=np.mean([r['p_warm'] for r in part]) if part else None,
                        observed_frequency=np.mean([r['event'] for r in part]) if part else None))
        for m1,p1,m2,p2 in [('sst_soi','all','damped','all'),('sst_soi','season','damped','season'),
                             ('sst_soi','season','sst_soi','all')]:
            a=[r for r in sample if r['model']==m1 and r['pool']==p1]
            b=[r for r in sample if r['model']==m2 and r['pool']==p2]
            assert [r['origin'] for r in a]==[r['origin'] for r in b]
            for k in ('covered','width','interval_score','brier'):
                d=yr_means(a,k,yrs)-yr_means(b,k,yrs);lo,hi=ci(d,draw)
                pairs.append(dict(lead=h,left=m1+'_'+p1,right=m2+'_'+p2,metric=k,
                                  difference=float(d.mean()),ci_low=lo,ci_high=hi))
    return scores,seasonal,pairs,reliability

def graphic(rows,out):
    # Fixed example of verification years 2014–2017, not used to select configurations.
    sub=[r for r in rows if r['model']=='sst_soi' and r['pool']=='season' and r['lead']==6
         and '2014-01'<=r['target']<='2017-12']
    sub.sort(key=lambda r:r['target'])
    l,r,t,b=64,805,105,352; n=len(sub)
    ymin=np.floor(min(min(z['lower80'],z['actual']) for z in sub))
    ymax=np.ceil(max(max(z['upper80'],z['actual']) for z in sub))
    X=lambda i:l+(r-l)*i/(n-1)
    Y=lambda v:b-(b-t)*(v-ymin)/(ymax-ymin)
    pack=lambda pairs:' '.join(f'{x:.1f},{y:.1f}' for x,y in pairs)
    s=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 847 424" role="img"><title>六个月预报的实况和 80% 预测区间</title><rect width="100%" height="100%" fill="#fafbf8"/><g font-family="Arial, Microsoft YaHei, sans-serif" fill="#273d3c">',
       '<text x="32" y="38" font-size="23">2015 年的强暖事件能落在预测区间内吗？</text>',
       '<text x="32" y="66" font-size="13">每个点来自不同起报月，均提前 6 个月。横轴为验证月；纵轴为 Niño-3.4 温距平（°C）。</text>']
    for tick in range(int(ymin),int(ymax)+1):
        s.append(f'<path d="M{l} {Y(tick)}H{r}" fill="none" stroke="#d4ddd7"/><text x="{l-12}" y="{Y(tick)+4}" text-anchor="end" font-size="13">{tick}</text>')
    poly=[(X(i),Y(z['upper80'])) for i,z in enumerate(sub)]+[(X(i),Y(sub[i]['lower80'])) for i in reversed(range(n))]
    s.append(f'<polygon points="{pack(poly)}" fill="#d2e9df" opacity=".85"/>')
    for key,col,dash in [('point','#257e69',' stroke-dasharray="5 3"'),('actual','#253a4a','')]:
        pts=[(X(i),Y(z[key])) for i,z in enumerate(sub)]
        s.append(f'<polyline points="{pack(pts)}" fill="none" stroke="{col}" stroke-width="2.3"{dash}/>')
    for i,z in enumerate(sub):
        if z['target'].endswith('-01'):
            s.append(f'<text x="{X(i)}" y="{b+22}" text-anchor="middle" font-size="13">{z["target"][:4]}</text>')
    s.append('<text x="64" y="402" font-size="14">实线　实况　　 绿虚线　海温 + SOI 点预报　　 绿色区域　按起报季节校准的 80% 区间</text></g></svg>')
    (out/'interval-example.svg').write_text(''.join(s),encoding='utf-8')

def run(archive,out):
    out.mkdir(parents=True,exist_ok=True)
    with archive.open(encoding='utf-8',newline='') as f: raw=list(csv.DictReader(f))
    rows=sequential(raw); scores,seasonal,pairs,reliability=diagnose(rows)
    for fname,rec in [('forecast_intervals',rows),('scores',scores),('conditional_coverage',seasonal),
                      ('contrasts',pairs),('reliability',reliability)]:
        export_csv(out/(fname+'.csv'),rec)
    graphic(rows,out)
    print(f'{len(rows)} issued predictive distributions; {len(scores)} score summaries.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,default=HERE.parent/'results'/'hindcasts.csv')
    p.add_argument('--out',type=Path,default=HERE/'results')
    a=p.parse_args();run(a.archive,a.out)
