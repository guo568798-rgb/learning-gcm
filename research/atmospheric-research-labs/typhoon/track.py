"""Western North Pacific track hindcasts: read JMA best-track text, fit, score.

Python >=3.10 + NumPy. Data and outputs are resolved relative to this script.
"""
from __future__ import annotations
import csv, gzip, hashlib, json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'/'bst_all.txt'
OUT=ROOT/'results'
R=6371.0088
TROP={2,3,4,5,9}
INIT={3,4,5,9}
LEADS=(12,24,48,72)
METHODS=('stationary','motion','clim','learned_motion','combined')
TRAIN,TEST,END=1981,2000,2022

@dataclass(frozen=True)
class Fix:
    time: datetime
    grade: int
    lat: float
    lon: float

@dataclass
class Storm:
    sid: str
    name: str
    points: dict
    first_year: int

def year2(y): return 1900+y if y>=51 else 2000+y

def parse(path):
    lines=Path(path).read_bytes().decode('ascii').splitlines()
    storms=[]; i=0
    while i<len(lines):
        if not lines[i].strip():i+=1;continue
        h=lines[i];i+=1
        if not h.startswith('66666'):raise ValueError(f'Expected storm header at line {i}.')
        words=h.split(); sid=words[1];count=int(words[2])
        # The JMA header has a fixed-width storm-name field (columns 31–50).
        name=h[30:50].strip(); fixes={}
        for line in lines[i:i+count]:
            w=line.split()
            if w[1] not in ('002','2'):raise ValueError(f'Unexpected data record: {line[:20]}')
            ts=w[0]; y=year2(int(ts[:2]))
            t=datetime(y,int(ts[2:4]),int(ts[4:6]),int(ts[6:8]))
            lat,lon=int(w[3])/10,int(w[4])/10
            if not (-90<=lat<=90 and 0<=lon<=360):raise ValueError((t,lat,lon))
            if t in fixes:raise ValueError(f'duplicate fix {sid} {t}')
            fixes[t]=Fix(t,int(w[2]),lat,lon)
        if len(fixes)!=count:raise ValueError(f'incomplete storm {sid}')
        storms.append(Storm(sid,name,fixes,min(fixes).year));i+=count
    return storms

def log_xy(lat0,lon0,lat1,lon1):
    """Spherical logarithm map at origin: east/north km; works across date line."""
    p0,p1=np.deg2rad(lat0),np.deg2rad(lat1)
    dl=np.deg2rad(np.asarray(lon1)-np.asarray(lon0))
    east=np.cos(p1)*np.sin(dl)
    north=np.cos(p0)*np.sin(p1)-np.sin(p0)*np.cos(p1)*np.cos(dl)
    cosine=np.clip(np.sin(p0)*np.sin(p1)+np.cos(p0)*np.cos(p1)*np.cos(dl),-1,1)
    sine=np.hypot(east,north)
    factor=R*np.divide(np.arctan2(sine,cosine),sine,out=np.ones_like(np.asarray(sine)),where=sine>1e-14)
    return np.stack((factor*east,factor*north),axis=-1)

def destination(lat,lon,xy):
    """Exponential map of a local east/north displacement in km onto the sphere."""
    p=np.deg2rad(lat); x,y=np.moveaxis(np.asarray(xy),-1,0)
    d=np.hypot(x,y)/R;b=np.arctan2(x,y)
    p2=np.arcsin(np.clip(np.sin(p)*np.cos(d)+np.cos(p)*np.sin(d)*np.cos(b),-1,1))
    dl=np.arctan2(np.sin(b)*np.sin(d)*np.cos(p),np.cos(d)-np.sin(p)*np.sin(p2))
    return np.rad2deg(p2),(np.asarray(lon)+np.rad2deg(dl))%360

def dist(lat,lon,lat2,lon2):
    # Haversine independent of log_xy.
    p,q=np.deg2rad(lat),np.deg2rad(lat2)
    a=np.sin((p-q)/2)**2+np.cos(p)*np.cos(q)*np.sin(np.deg2rad(np.asarray(lon2)-np.asarray(lon))/2)**2
    return 2*R*np.arcsin(np.sqrt(np.clip(a,0,1)))

def feature_matrix(lat,lon,day,v6,v12):
    """Only issue-time or older quantities. Center longitude around basin."""
    a=(np.asarray(lat)-20)/10
    b=((np.asarray(lon)-140+180)%360-180)/20
    phase=np.asarray(day)*2*np.pi/365.2425
    s,c=np.sin(phase),np.cos(phase)
    climate=np.stack([a,b,s,c,a*a,b*b,a*b,a*s,a*c,b*s,b*c],axis=1)
    east,north=v12.T
    # Past 6h minus past 12h describes recent acceleration without future fixes.
    dv=v6-v12
    mot=np.stack([east,north,dv[:,0],dv[:,1],east*a,north*a,east*b,north*b],axis=1)
    return climate,np.concatenate([climate,mot],axis=1)

def encode_origins(storms):
    rows=[]; misses=Counter()
    for st in storms:
        if not TRAIN<=st.first_year<=END:continue
        for t,p in sorted(st.points.items()):
            if t.hour%6 or p.grade not in INIT:continue
            misses['eligible_tropical_storm_strength_synoptic_initial_fixes']+=1
            past=[st.points.get(t-timedelta(hours=n)) for n in (6,12)]
            if not all(p0 and p0.grade in TROP for p0 in past):continue
            # Selection uses future stages ONLY for scoring each horizon, not for predictors.
            targets={}
            for lead in LEADS:
                steps=[st.points.get(t+timedelta(hours=step)) for step in range(6,lead+1,6)]
                if all(v is not None and v.grade in TROP for v in steps):targets[lead]=steps[-1]
            misses['eligible_with_past12']+=1
            for L in targets:misses['verifiable_'+str(L)]+=1
            if targets:rows.append((st,t,p,past[0],past[1],targets))
    return rows,dict(misses)

def training_mask(storm_year,valid,year):
    return (storm_year<year)&(valid<np.datetime64(f'{year:04d}-01-01T00','h'))

def ridge(X,Y,Z,strength=.001):
    """Standardization and mean target fit only on current training set.

    Minimizes mean squared error plus strength*sum(non-intercept coefficients²).
    """
    mu=X.mean(axis=0); sd=X.std(axis=0); sd=np.where(sd>1e-12,sd,1.)
    x=(X-mu)/sd; target_mean=Y.mean(axis=0)
    coef=np.linalg.solve(x.T@x+len(x)*strength*np.eye(x.shape[1]),x.T@(Y-target_mean))
    return (Z-mu)/sd@coef+target_mean

def paired_stat(err_m,err_c,storm,repeat=3000):
    # Paired whole-storm bootstrap; metric is origin-weighted mean km.
    ids,inv=np.unique(storm,return_inverse=True)
    sums=np.bincount(inv,weights=err_m-err_c);counts=np.bincount(inv)
    rng=np.random.default_rng(60921)
    blocks=rng.integers(0,len(ids),size=(repeat,len(ids)))
    draws=sums[blocks].sum(axis=1)/counts[blocks].sum(axis=1)
    return float(np.mean(err_m-err_c)),list(map(float,np.quantile(draws,[.025,.975])))

def write(name,rows,compressed=False):
    opener=gzip.open if compressed else open
    with opener(OUT/name,'wt',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def run(storms):
    OUT.mkdir(exist_ok=True)
    orig,counts=encode_origins(storms);result=[];forecasts=[];annual=[];summary=[]
    for L in LEADS:
        rows=[r for r in orig if L in r[-1]]
        years=np.array([r[0].first_year for r in rows])
        times=np.array([r[1] for r in rows],dtype='datetime64[h]');valid=times+np.timedelta64(L,'h')
        lat,lon=np.array([(r[2].lat,r[2].lon) for r in rows]).T
        ylat,ylon=np.array([(r[-1][L].lat,r[-1][L].lon) for r in rows]).T
        xy=log_xy(lat,lon,ylat,ylon)
        v={}
        for h,i in ((6,3),(12,4)):
            plat,plon=np.array([(r[i].lat,r[i].lon) for r in rows]).T
            v[h]=-log_xy(lat,lon,plat,plon)/h
        cs,bs=feature_matrix(lat,lon,[r[1].timetuple().tm_yday-1 for r in rows],v[6],v[12])
        vm=np.column_stack((v[12],v[6]-v[12]))
        for yr in range(TEST,END+1):
            train=training_mask(years,valid,yr); idx=np.where(years==yr)[0]
            if not len(idx):continue
            if np.unique(years[train]).size<15:raise ValueError(f'too few training seasons for {yr}')
            if max(valid[train])>=np.datetime64(f'{yr}-01-01T00','h'):raise AssertionError('future training target')
            xhat={'stationary':np.zeros((len(idx),2)),'motion':v[12][idx]*L,
                 'clim':ridge(cs[train],xy[train]/L,cs[idx])*L,
                 'learned_motion':ridge(vm[train],xy[train]/L,vm[idx])*L,
                 'combined':ridge(bs[train],xy[train]/L,bs[idx])*L}
            pred={m:destination(lat[idx],lon[idx],xhat[m]) for m in METHODS}
            err={m:dist(*pred[m],ylat[idx],ylon[idx]) for m in METHODS}
            annual.append({'season':yr,'lead_h':L,'n_train':int(train.sum()),'latest_training_label_utc':str(max(valid[train])),
                           'n_test':len(idx),'n_test_storms':len({rows[i][0].sid for i in idx}),
                           **{m+'_mean_km':float(err[m].mean()) for m in METHODS}})
            for j,i in enumerate(idx):
                st,t,p,p6,p12,targets=rows[i]
                row={'season':yr,'storm_id':st.sid,'name':st.name,'issue_utc':t.strftime('%Y-%m-%d %H'),
                     'lead_h':L,'all_leads':int(72 in targets),'issue_lat':p.lat,'issue_lon':p.lon,
                     'valid_lat':ylat[i],'valid_lon':ylon[i]}
                for m in METHODS:
                    row[m+'_lat']=round(float(pred[m][0][j]),5);row[m+'_lon']=round(float(pred[m][1][j]),5)
                    row[m+'_km']=round(float(err[m][j]),5)
                forecasts.append(row)
    for L in LEADS:
        for label,subset in [('each_lead',lambda r:True),('same_origins_as_72h',lambda r:r['all_leads']==1)]:
            sel=[r for r in forecasts if r['lead_h']==L and subset(r)]
            ids=np.array([r['storm_id'] for r in sel]); seasons=np.array([r['season'] for r in sel])
            scores={m:np.array([r[m+'_km'] for r in sel]) for m in METHODS}
            delta,ci=paired_stat(scores['motion'],scores['combined'],ids)
            _,ci_year=paired_stat(scores['motion'],scores['combined'],seasons)
            cls,cls_ci=paired_stat(scores['clim'],scores['combined'],ids)
            vm,vm_ci=paired_stat(scores['learned_motion'],scores['combined'],ids)
            out={'sample':label,'lead_h':L,'origin_count':len(sel),'storm_count':len(set(ids)),'season_count':len(set(seasons)),
                 **{m+'_mean_km':float(scores[m].mean()) for m in METHODS},
                 **{m+'_median_km':float(np.median(scores[m])) for m in METHODS},
                 'motion_minus_combined_km':delta,'storm_ci95_low_km':ci[0],'storm_ci95_high_km':ci[1],
                 'season_ci95_low_km':ci_year[0],'season_ci95_high_km':ci_year[1],
                 'clim_minus_combined_km':cls,'clim_minus_combined_ci_low':cls_ci[0],'clim_minus_combined_ci_high':cls_ci[1],
                 'learned_motion_minus_combined_km':vm,'learned_motion_minus_combined_ci_low':vm_ci[0],
                 'learned_motion_minus_combined_ci_high':vm_ci[1],
                 'combined_skill_vs_motion_percent':100*(1-scores['combined'].mean()/scores['motion'].mean())}
            summary.append(out)
    st=next(s for s in storms if s.sid=='2009' and s.first_year==2020)
    assert st.name.strip().upper()=='MAYSAK',repr(st.name)
    select=[r for r in forecasts if r['storm_id']=='2009' and r['issue_utc'] in ('2020-08-30 00','2020-09-01 00')]
    obs=[dict(utc=t.strftime('%Y-%m-%d %H'),lat=p.lat,lon=p.lon,grade=p.grade) for t,p in sorted(st.points.items()) if t.hour%6==0]
    write('lead_summary.csv',summary);write('by_season.csv',annual)
    write('forecasts.csv.gz',forecasts,True);write('maysak_forecasts.csv',select);write('maysak_track.csv',obs)
    meta={'dataset_sha256':hashlib.sha256(DATA.read_bytes()).hexdigest(),'number_of_archive_storms':len(storms),
          'archive_first_fix':str(min(min(s.points) for s in storms)), 'archive_last_fix':str(max(max(s.points) for s in storms)),
          'first_training_genesis_year':TRAIN,'first_test_genesis_year':TEST,'last_test_genesis_year':END,
          'n_test_storms_with_at_least_one_verification':len(set(r['storm_id'] for r in forecasts)),'filtered_counts_training_and_test':counts,
          'test_forecast_rows':len(forecasts),'earth_radius_km':R,'ridge_penalty_per_sample':.001,
          'bootstrap_repeats':3000,'bootstrap_seed':60921}
    (OUT/'summary.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    return summary

if __name__=='__main__':
    rows=run(parse(DATA))
    for r in rows:
        if r['sample']=='each_lead':
            print(r['lead_h'],r['origin_count'],r['storm_count'],*(round(r[m+'_mean_km'],1) for m in METHODS),
                  'CIs',round(r['storm_ci95_low_km'],1),round(r['storm_ci95_high_km'],1))
    from figures import plots
    plots()
