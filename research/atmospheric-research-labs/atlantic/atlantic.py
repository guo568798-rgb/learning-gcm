"""Out-of-time validation of the two-site reconstruction of winter Atlantic Z500.

Run: python atlantic.py       Dependencies: Python, NumPy.
No online data, plotting packages or fitted external index required.
"""
from pathlib import Path
from datetime import datetime,timedelta
import csv,json,hashlib
import numpy as np
from read_classic import read_nc
HERE=Path(__file__).resolve().parent
SITES=((37.5,-25.0),(65.0,-22.5))

def load():
    p=HERE/"data/hgt_djf.nc"
    assert hashlib.sha256(p.read_bytes()).hexdigest()=="2023b8194390343ebeb7d534a6e675ba56e9c8f013cc07a3fb0abadce48efee2"
    d,a,_=read_nc(p)
    # CF mixed Gregorian calendar. Julian epoch 0001-01-01 is 2 days earlier
    # than Python's proleptic Gregorian date with the same label.
    to_date=lambda h:datetime(1,1,1)+timedelta(hours=float(h)-48)
    bounds=[tuple(map(to_date,x)) for x in d["bounds_time"]]
    assert all(x.month==12 and x.day==1 and y.month==3 and y.day==1 and y.year==x.year+1 for x,y in bounds)
    years=np.array([y.year for x,y in bounds]);lat=d["latitude"];lon=d["longitude"]
    z=np.array(d["z"][:,0],dtype=float)
    assert np.isfinite(z).all() and (z!=float(a["z"]["missing_value"][0])).all() and float(d['pressure'][0])==500
    return years,lat,lon,z

def series_cpc(years):
    with (HERE/"data/cpc_nao_1949_2012.csv").open() as f:
        d={int(r['year']):r for r in csv.DictReader(f)}
    return np.array([np.mean(v) if min(v)>-90 else np.nan for v in [
        [float(d.get(y-1,{}).get('dec',-99.9)),float(d.get(y,{}).get('jan',-99.9)),float(d.get(y,{}).get('feb',-99.9))] for y in years]])

def haversine(lat,lon,a,b):
    d=np.pi/180
    h=np.sin((lat-a)*d/2)**2+np.cos(a*d)*np.cos(lat*d)*np.sin((lon-b)*d/2)**2
    return 6371*2*np.arcsin(np.minimum(1,np.sqrt(h)))

def corr(a,b):
    ok=np.isfinite(a)&np.isfinite(b)
    return float(np.corrcoef(a[ok],b[ok])[0,1]) if ok.sum()>2 else float('nan')

def ols(x,y,n):
    x=np.column_stack((np.ones(len(x)),x))
    return x@np.linalg.lstsq(x[:n],y[:n],rcond=None)[0]

def circular_ci(a,b,block=3):
    n=len(a);rng=np.random.default_rng(1408)
    ix=((rng.integers(0,n,(4000,(n+block-1)//block,1))+np.arange(block))%n).reshape(4000,-1)[:,:n]
    aa=a[ix];bb=b[ix];aa=aa-aa.mean(1,keepdims=True);bb=bb-bb.mean(1,keepdims=True)
    v=(aa*bb).sum(1)/np.sqrt((aa**2).sum(1)*(bb**2).sum(1))
    return np.nanquantile(v,[.025,.975]).tolist()

def compute(years,lat,lon,z,cut,exclude,random_count=400):
    n=int((years<=cut).sum());assert 2<n<len(years)-2
    la,lo=np.meshgrid(lat,lon,indexing="ij")
    keep=(la>=20)&(la<=80)  # avoid polar degeneracy, fixed domain in every split
    for a,b in SITES:
        if exclude:keep &= haversine(la,lo,a,b)>exclude
    siteidx=[(np.where(lat==a)[0][0],np.where(lon==b)[0][0]) for a,b in SITES]
    w=np.sqrt(np.cos(np.deg2rad(la[keep]))) # amplitude weight, squared in loss
    clim=z[:n].mean(0);anom=z-clim
    x=anom[:,keep]*w
    # Snapshot method avoids a large space-by-space covariance matrix.
    es,u=np.linalg.eigh(x[:n]@x[:n].T);order=np.argsort(es)[::-1]
    es=es[order];u=u[:,order];v=(u[:,0]@x[:n])/np.sqrt(es[0])
    raw=x@v
    # Sign fixed only on training winters, using broad midlatitude minus polar height.
    south=(la[keep]>=32.5)&(la[keep]<=47.5);north=la[keep]>=60
    dip=np.average(anom[:,keep][:,south],weights=w[south]**2,axis=1)-np.average(anom[:,keep][:,north],weights=w[north]**2,axis=1)
    sign=1 if corr(raw[:n],dip[:n])>=0 else -1
    v*=sign;raw*=sign;scale=raw[:n].std(ddof=1);target=raw/scale
    y=anom[:,[i for i,j in siteidx],[j for i,j in siteidx]]
    yy=y/y[:n].std(axis=0,ddof=1)
    models={'south_only':ols(yy[:,0],target,n),'north_only':ols(yy[:,1],target,n),
            'fixed_difference':ols(yy[:,0]-yy[:,1],target,n),'two_site_fit':ols(yy,target,n)}
    scores={}; test=slice(n,None);tot=float((x[test]**2).sum())
    def field_skill(pc):
        return float(1-((x[test]-np.outer(pc[test]*scale,v))**2).sum()/tot)
    for k,pred in models.items():
        scores[k]={'correlation':corr(target[test],pred[test]),'pc_rmse':float(np.mean((target[test]-pred[test])**2)**.5),'spatial_skill':field_skill(pred)}
    conf=circular_ci(target[test],models["two_site_fit"][test])
    # Matched control: retain both latitudes and sample longitudes with replacement.
    rng=np.random.default_rng(917);null=[]
    for _ in range(random_count):
        j1,j2=rng.integers(len(lon),size=2)
        y2=np.stack([anom[:,siteidx[0][0],j1],anom[:,siteidx[1][0],j2]],axis=1)
        null.append(corr(target[test],ols(y2,target,n)[test]))
    ref=series_cpc(years)
    meta={'training_last':cut,'first':int(years[0]),'last':int(years[-1]),'n_fit':n,'n_test':len(years)-n,'exclusion_radius_km':exclude,'n_grid':int(keep.sum()),'train_eof1_fraction':float(es[0]/es.sum()),'train_eof2_fraction':float(es[1]/es.sum()),'scores':scores,'two_site_corr_ci_block3':conf,'oracle_full_field_spatial_skill':field_skill(target),'climatology_pc_rmse':float(np.sqrt(np.mean(target[test]**2))),'cpc_vs_fullpc_test_corr':corr(ref[test],target[test]),'cpc_vs_two_sites_test_corr':corr(ref[test],models['two_site_fit'][test]),'reference_pair_corr_median':float(np.median(null)),'fraction_reference_pairs_below_chosen':float(np.mean(np.array(null)<scores['two_site_fit']['correlation']))}
    pattern=np.full(la.shape,np.nan);pattern[keep]=v*scale/w
    return meta,target,models['two_site_fit'],ref,pattern

def write_csv(name,rows):
    with (HERE/'results'/name).open('w',newline='',encoding='utf-8') as f:
        out=csv.DictWriter(f,fieldnames=rows[0].keys());out.writeheader();out.writerows(rows)

def svg(yrs,lat,lon,pattern,truth,pred):
    # This is a lat/lon grid diagram, not an equal-area geographic projection.
    W,H=725,520; x0,y0,mw,mh=76,55,586,250
    E=['<svg xmlns="http://www.w3.org/2000/svg" width="725" height="520" viewBox="0 0 725 520"><rect width="100%" height="100%" fill="#fffcf7"/><g font-family="Arial, Microsoft YaHei, sans-serif" fill="#1a2937">']
    def tx(x,y,s,size=12,anchor='start'):E.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{s}</text>')
    tx(x0,31,'1948–1992 冬季训练所得的第一空间模态',19)
    step=mw/len(lon); dy=mh/25
    xpos=lambda l:x0+(l-lon.min())/2.5*step+step/2
    ypos=lambda a:y0+(80-a)/2.5*dy+dy/2
    limit=np.nanmax(abs(pattern));z0=np.array([246,244,235])
    for i,a in enumerate(lat):
        for j,b in enumerate(lon):
            if not np.isfinite(pattern[i,j]):continue
            val=pattern[i,j]/limit;cc=np.array([158,58,40]) if val>0 else np.array([38,90,143])
            color="#%02x%02x%02x"%tuple(np.rint(z0+(cc-z0)*abs(val)).astype(int))
            E.append(f'<rect x="{xpos(b)-step/2:.2f}" y="{ypos(a)-dy/2:.2f}" width="{step+.15:.2f}" height="{dy+.15:.2f}" fill="{color}"/>')
    for a,b in SITES:E.append(f'<circle cx="{xpos(b):.2f}" cy="{ypos(a):.2f}" r="5" fill="white" stroke="black" stroke-width="2"/>')
    for a in (20,40,60,80):tx(x0-8,ypos(a)+4,f'{a}°N',11,'end')
    for l in (-80,-40,0,40):tx(xpos(l),y0+mh+16,f'{abs(l)}°'+('W' if l<0 else 'E' if l>0 else ''),11,'middle')
    tx(x0,340,'红 / 蓝为同一环流指数正位相下的正 / 负高度异常，白圈为两个取样点。',12)
    tx(x0,382,'1993–2012 冬季验证　　全场投影（深蓝）与双点重建（橙）',15)
    xx=np.linspace(x0,x0+mw,len(yrs));low=min(truth.min(),pred.min());hi=max(truth.max(),pred.max())
    yy=lambda y:397+77*(hi-y)/(hi-low)
    E.append(f'<path d="M{x0} {yy(0):.2f}h{mw}" stroke="#b8bbb4" fill="none"/>');tx(x0-7,yy(0)+4,'0',11,'end')
    for y in (int(np.ceil(low)),int(np.floor(hi))):
        if y:tx(x0-7,yy(y)+4,str(y),11,'end')
    for vals,color in ((truth,"#174e6c"),(pred,"#c9682c")):
        points=' '.join(f'{x:.2f},{yy(y):.2f}' for x,y in zip(xx,vals))
        E.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.4"/>')
    for j in (0,7,12,19):tx(xx[j],502,str(yrs[j]),11,'middle')
    E.append('</g></svg>');(HERE/'results/atlantic.svg').write_text(''.join(E),encoding='utf-8')

def main():
    (HERE/'results').mkdir(exist_ok=True);years,lat,lon,z=load();allmeta=[];ts=[];patt=[]
    for cut in [1982,1992]:
        for exc in [0,750]:
            meta,t,p,c,m=compute(years,lat,lon,z,cut,exc);allmeta.append(meta)
            for y,a,b,v in zip(years,t,p,c):
                ts.append(dict(train_last=cut,exclude_km=exc,winter=int(y),set='fit' if y<=cut else 'test',pc=a,two_site=b,cpc_djf=v if np.isfinite(v) else ''))
            if cut==1992 and exc==0:
                svg(years[years>cut],lat,lon,m,t[years>cut],p[years>cut])
                for i,a in enumerate(lat):
                    for j,b in enumerate(lon):
                        if np.isfinite(m[i,j]):patt.append(dict(lat=a,lon=b,height_per_pc_sd=m[i,j]))
    (HERE/'results/metrics.json').write_text(json.dumps(allmeta,indent=2,allow_nan=False),encoding='utf-8')
    write_csv('index_by_winter.csv',ts);write_csv('training_pattern.csv',patt)
    print(json.dumps(allmeta,indent=1))

if __name__=='__main__':main()
