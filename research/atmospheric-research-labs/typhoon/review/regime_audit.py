"""Post-hoc diagnostic by fixed issue-time regimes. Python + NumPy.

Independent JMA archive decoding and spherical validation; no model refits.
Run after ../track.py; relative file paths are resolved against this script.
"""
import csv
import gzip
import math
import json
import hashlib
from collections import defaultdict
from datetime import datetime,timedelta
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
R=6371.0088;TROP={2,3,4,5,9};INIT={3,4,5,9}
BASES=('motion','learned_motion','clim')
def read_archive():
    records={};k=None;left=0
    for raw in (ROOT/'data'/'bst_all.txt').read_text(encoding='ascii').splitlines():
        if not raw.strip():continue
        parts=raw.split()
        if parts[0]=='66666':
            assert left==0; sid=parts[1];left=int(parts[2]);k=None;continue
        assert left>0
        left-=1
        d=parts[0];yr=int(d[:2]);year=(1900 if yr>=51 else 2000)+yr
        dt=datetime.strptime(str(year)+d[2:],'%Y%m%d%H');p=(int(parts[2]),int(parts[3])*.1,int(parts[4])*.1)
        if k is None:k=(year,sid);assert k not in records;records[k]={}
        assert dt not in records[k]
        records[k][dt]=p
    assert left==0;return records

def xyz(lat,lon):
    p,l=map(math.radians,(lat,lon))
    return np.array([math.cos(p)*math.cos(l),math.cos(p)*math.sin(l),math.sin(p)])

def dist(a,b):
    x=xyz(*a);y=xyz(*b)
    return R*math.atan2(float(np.linalg.norm(np.cross(x,y))),float(x@y))

def regime(p,past):
    # Zonal part of terminal (not initial) great-circle translation of past 12h.
    x=xyz(*p);y=xyz(*past);r=math.radians(p[1])
    east=np.array([-math.sin(r),math.cos(r),0.]);dot=float(x@y)
    perp=y-dot*x;s=float(np.linalg.norm(perp));theta=math.atan2(s,dot)
    u=-R*(theta/s if s>1e-14 else 1)*float(east@perp)/12
    return ('L' if p[0]<25 else 'H')+('_W' if u < -2 else '_E' if u>2 else '_M'),u

def write(name,rows):
    with (HERE/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def paired(base,mod,ids,rng,nboot=5000):
    ids,inv=np.unique(ids,return_inverse=True);K=len(ids)
    counts=np.bincount(inv); total=np.bincount(inv,weights=base-mod)
    sampled=rng.integers(0,K,(nboot,K))
    ratio=total[sampled].sum(axis=1)/counts[sampled].sum(axis=1)
    means=(total/counts)[sampled].mean(axis=1)
    ci=np.quantile(ratio,[.025,.975]);eci=np.quantile(means,[.025,.975])
    return dict(point=float((base-mod).mean()),lo=float(ci[0]),hi=float(ci[1]),
                equal=float(np.mean(total/counts)),equal_lo=float(eci[0]),equal_hi=float(eci[1]))

def run():
    archive=read_archive();elig={};eligible_count=defaultdict(int)
    # Denominator includes all issue-time eligible origins, including those
    # whose later stages are missing, extratropical or otherwise unverifiable.
    for (year,sid),fixes in archive.items():
        if not 2000<=year<=2022:continue
        for t,fix in fixes.items():
            if t.hour%6 or fix[0] not in INIT:continue
            past0=fixes.get(t-timedelta(hours=6));past=fixes.get(t-timedelta(hours=12))
            if not past or not past0 or past[0] not in TROP or past0[0] not in TROP:continue
            reg,u=regime(fix[1:],past[1:]); eligible_count[reg]+=1
            elig[(year,sid,t)]=(reg,u,fix)
    by=defaultdict(list);dups=set();maxerr=0.;main_check=[]
    with gzip.open(ROOT/'results'/'forecasts.csv.gz','rt',encoding='utf-8',newline='') as f:
        for r in csv.DictReader(f):
            L=int(r['lead_h'])
            if L not in (24,48):continue
            y=int(r['season']);k=r['storm_id'];t=datetime.strptime(r['issue_utc'],'%Y-%m-%d %H')
            assert (y,k,t,L) not in dups;dups.add((y,k,t,L))
            reg,u,fix=elig[(y,k,t)];v=archive[y,k][t+timedelta(hours=L)][1:]
            assert abs(fix[1]-float(r['issue_lat']))<1e-6 and abs(fix[2]-float(r['issue_lon']))<1e-6
            assert abs(v[0]-float(r['valid_lat']))<1e-6 and abs(v[1]-float(r['valid_lon']))<1e-6
            for m in ('combined',*BASES):
                approx=dist((float(r[m+'_lat']),float(r[m+'_lon'])),v)
                maxerr=max(maxerr,abs(float(r[m+'_km'])-approx))
            by[L,reg].append(r)
            if y==2020 and k=='2009' and t==datetime(2020,9,1):
                main_check.append(dict(lead_h=L,issue_lat=fix[1],issue_lon=fix[2],issue_regime=reg,
                    issue_east_velocity_kmh=u,verified_lat=v[0],verified_lon=v[1],
                    motion_error_km=r['motion_km'],combined_error_km=r['combined_km']))
    assert maxerr<.002
    # Independent check of exact membership of all published 24h and 48h pairs.
    expect=set()
    for (y,s,t),(reg,_,_) in elig.items():
        for L in (24,48):
            if all((p:=archive[y,s].get(t+timedelta(hours=h))) and p[0] in TROP for h in range(6,L+1,6)):
                expect.add((y,s,t,L))
    assert expect==dups
    scores=[];gains=[];coverage=[]; rng=np.random.default_rng(763101)
    for L in (24,48):
        for reg in sorted(eligible_count):
            rows=by[L,reg]
            y=np.array([int(r['season']) for r in rows]);ids=[str(r['season'])+r['storm_id'] for r in rows]
            count=len(rows);storms=len(set(ids))
            assert storms>=30 and len(set(y))>=15
            err={m:np.array([float(r[m+'_km']) for r in rows]) for m in ('combined',*BASES)}
            confirm=len([r for r in rows if int(r['all_leads'])==1])
            coverage.append(dict(lead_h=L,regime=reg,all_issue_eligible=eligible_count[reg],verified=count,
                retained_pct=100*count/eligible_count[reg],also_verified_to_72h=confirm,distinct_storms=storms,distinct_seasons=len(set(y))))
            score=dict(lead_h=L,regime=reg,n_origins=count,n_storms=storms)
            for m,v in err.items():
                score[m+'_mean_km']=float(v.mean());score[m+'_p90_km']=float(np.quantile(v,.9))
                score[m+'_above500_pct']=100*float(np.mean(v>500))
            scores.append(score)
            for m in BASES:
                base=err[m];mod=err['combined'];st=paired(base,mod,ids,rng);yr=paired(base,mod,y,rng)
                gaps=np.array([(base[y==yy]-mod[y==yy]).mean() for yy in np.unique(y)])
                gains.append(dict(lead_h=L,regime=reg,baseline=m,positive_means_combined_better=st['point'],
                    storm_boot_lo=st['lo'],storm_boot_hi=st['hi'],season_boot_lo=yr['lo'],season_boot_hi=yr['hi'],
                    equal_storm_mean_gap=st['equal'],equal_storm_lo=st['equal_lo'],equal_storm_hi=st['equal_hi'],
                    combined_better_origins_pct=float(100*(mod<base).mean()),positive_seasons=int(sum(gaps>0)),
                    number_seasons=len(gaps)))
    write('regime_errors.csv',scores);write('paired_gains.csv',gains);write('selection.csv',coverage);write('maysak_check.csv',main_check)
    meta=dict(archive_sha256=hashlib.sha256((ROOT/'data'/'bst_all.txt').read_bytes()).hexdigest(),
        validated_forecasts=len(dups),max_recomputed_distance_discrepancy_km=maxerr,issue_eligible=sum(eligible_count.values()),
        forecast_method_names=['combined',*BASES],years=[2000,2022],seed=763101,bootstrap_draws=5000)
    (HERE/'audit.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8');print(meta)
if __name__=='__main__':run()
