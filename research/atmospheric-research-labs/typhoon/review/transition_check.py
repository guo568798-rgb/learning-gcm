"""Freeze the original 48h fits and compare verification sample definitions.

Only verification is expanded, to archived post-transition positions. New
predictions are made at the same issue times with unchanged training rules.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import csv,gzip
from collections import defaultdict
from datetime import timedelta
import numpy as np
import track
from regime_audit import HERE,ROOT,paired,regime,write

def arrays(rows):
    lat,lon=np.array([(r[2].lat,r[2].lon) for r in rows]).T
    v={}
    for h,j in ((6,3),(12,4)):
        a,b=np.array([(r[j].lat,r[j].lon) for r in rows]).T
        v[h]=-track.log_xy(lat,lon,a,b)/h
    _,X=track.feature_matrix(lat,lon,[r[1].timetuple().tm_yday-1 for r in rows],v[6],v[12])
    return lat,lon,v[12],X

def main():
    storms=track.parse(track.DATA)
    trained,_=track.encode_origins(storms)
    rows=[r for r in trained if 48 in r[-1]]
    lat,lon,v,X=arrays(rows);y=np.array([(r[-1][48].lat,r[-1][48].lon) for r in rows])
    target=track.log_xy(lat,lon,*y.T)/48
    train_year=np.array([r[0].first_year for r in rows])
    valid=np.array([r[1]+timedelta(hours=48) for r in rows],dtype='datetime64[h]')
    with gzip.open(ROOT/'results/forecasts.csv.gz','rt',encoding='utf-8',newline='') as f:
        old={(int(r['season']),r['storm_id'],r['issue_utc']):r for r in csv.DictReader(f) if r['lead_h']=='48'}
    by=defaultdict(list);matched=0;maxdiff=0.
    for yr in range(track.TEST,track.END+1):
        keep=track.training_mask(train_year,valid,yr)
        test=[]
        for st in storms:
            if st.first_year!=yr:continue
            for t,p in sorted(st.points.items()):
                if t.hour%6 or p.grade not in track.INIT:continue
                p6=st.points.get(t-timedelta(hours=6));p12=st.points.get(t-timedelta(hours=12))
                if not (p6 and p12 and p6.grade in track.TROP and p12.grade in track.TROP):continue
                future=[st.points.get(t+timedelta(hours=h)) for h in range(6,49,6)]
                if not all(f is not None and f.grade in track.TROP|{6} for f in future):continue
                # The only new class is a storm that passes through extratropical
                # stage 6 within 48h. Every future position must still exist.
                tropical=all(f.grade in track.TROP for f in future)
                reg,_=regime((p.lat,p.lon),(p12.lat,p12.lon))
                test.append((st,t,p,p6,p12,future[-1],tropical,reg))
        a,b,v0,Z=arrays(test)
        yc=np.array([(r[5].lat,r[5].lon) for r in test])
        pred=track.ridge(X[keep],target[keep],Z)*48
        ec=track.dist(*track.destination(a,b,pred),*yc.T)
        em=track.dist(*track.destination(a,b,v0*48),*yc.T)
        for row,c,m in zip(test,ec,em):
            st,t,*_=row;k=(yr,st.sid,t.strftime('%Y-%m-%d %H'));tropical,reg=row[-2:]
            assert (k in old)==tropical
            if tropical:
                matched+=1; maxdiff=max(maxdiff,abs(c-float(old[k]['combined_km'])),abs(m-float(old[k]['motion_km'])))
            for lab in (['tropical','expanded'] if tropical else ['transition','expanded']):
                for r in (reg,'ALL'):
                    by[lab,r].append((yr,st.sid,t,c,m))
    assert matched==len(old) and maxdiff<.00002
    out=[];rng=np.random.default_rng(51324)
    for (lab,reg),sub in sorted(by.items()):
        ec=np.array([d[3] for d in sub]); em=np.array([d[4] for d in sub])
        ids=np.array([f"{d[0]}-{d[1]}" for d in sub]);n=len(set(ids))
        stats=paired(em,ec,ids,rng)
        out.append(dict(sample=lab,regime=reg,n_origins=len(sub),n_storms=n,combined_mean_km=ec.mean(),
            motion_mean_km=em.mean(),gain_km=stats['point'],storm_ci95_low=stats['lo'],storm_ci95_high=stats['hi'],
            combined_p90_km=np.quantile(ec,.9),above500_pct=100*np.mean(ec>500)))
    write('extended_verification.csv',out)
    print(f'Original {matched} cases reproduced; max distance discrepancy {maxdiff:.8f} km.')
    (HERE/'replication_check.txt').write_text(
        f'Original 48h records {matched}. Max absolute distance difference {maxdiff:.9f} km.\n',
        encoding='utf-8')
    for row in out:
        if row['regime'] in ('ALL','H_E'): print(row)
if __name__=='__main__':main()
