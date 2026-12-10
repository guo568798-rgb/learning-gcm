"""Coarse-grid low/cyclonic-feature identifiability. No future best tracks enter tracking."""
import csv
import io
import math
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
R = 6371.0088
RDRY = 287.05
SEED = (26.9,126.)
DOMAIN = (12.,54.,104.,155.)

def distance(lat1,lon1,lat2,lon2):
    a,b = np.deg2rad(lat1),np.deg2rad(lat2)
    h = np.sin((b-a)/2)**2+np.cos(a)*np.cos(b)*np.sin(np.deg2rad(lon2-lon1)/2)**2
    return 2*R*np.arcsin(np.sqrt(np.clip(h,0,1)))

def p_reduced(ps,phi,temp):
    return ps*np.exp(phi/(RDRY*temp))/100.

def vorticity(u,v,lat,lon):
    p,l=np.deg2rad(lat),np.deg2rad(lon)
    c=np.cos(p)[:,None]
    return (np.gradient(v,l,axis=-1,edge_order=2)-np.gradient(u*c,p,axis=-2,edge_order=2))/(1000*R*c)

def candidates(field,lat,lon,criterion,cut):
    """8-neighbour min + minimum rise in hPa, or 8-neighbour positive vorticity max in 1e-5/s."""
    out=[]
    for i,y in enumerate(lat[1:-1],1):
        for j,x in enumerate(lon[1:-1],1):
            if not (DOMAIN[0]<=y<=DOMAIN[1] and DOMAIN[2]<=x<=DOMAIN[3]): continue
            v=field[i,j]
            a=np.delete(field[i-1:i+2,j-1:j+2].reshape(-1),4)
            if not np.all(np.isfinite(a)) or not np.isfinite(v): continue
            gap=float(np.min(a-v) if criterion=="pressure" else np.min(v-a))
            if gap<=0: continue
            if (gap if criterion=="pressure" else v) < cut: continue
            out.append((float(y),float(x),float(v),gap))
    return out

def link(series,hours,seed=SEED,offset=650.,speed=35.):
    """Return None from the first missing observation. Select nearest previous candidate only."""
    loc=seed
    out=[]
    for k,(c,h) in enumerate(zip(series,hours,strict=True)):
        radius=900. if k==0 else offset+speed*(h-hours[k-1])
        if loc is not None:
            allowed=sorted((float(distance(*loc,*p[:2])),p) for p in c)
            if allowed and allowed[0][0]<=radius:
                item=allowed[0][1]
                loc=item[:2]
                out.append(item)
                continue
        loc=None
        out.append(None)
    return out

def best_track():
    import datetime as dt
    origin=dt.datetime(2020,9,1)
    with (BASE/"maysak_track.csv").open(encoding="utf-8-sig") as f:
        return {round((dt.datetime.strptime(r["utc"],"%Y-%m-%d %H")-origin).total_seconds()/3600):
                (float(r["lat"]),float(r["lon"]),int(r["grade"])) for r in csv.DictReader(f)}

def write_table(path,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def experiment(d,kind,key):
    hrs=d["lead"] if key=="model" else d["analysis_lead"]
    lat,lon=d["latitude"],d["longitude"]
    ps,phi=d["ps_"+key],d["phi_"+key]
    wind=vorticity(d["u_"+key],d["v_"+key],lat,lon)*1e5
    rows,near=[],[]
    truth=best_track()
    for method,temp,threshold,fld in [
        *(("pressure",temp,threshold,p_reduced(ps,phi,temp)) for temp in (275.,290.,305.) for threshold in (0.,1.,2.)),
        *(("vorticity",0.,threshold,wind) for threshold in (0.,1.,2.))]:
        cs=[candidates(a,lat,lon,method,threshold) for a in fld]
        for rad in (450.,650.,850.):
            chain=link(cs,hrs,offset=rad)
            for h,lis,p in zip(hrs,cs,chain,strict=True):
                y,x,_=truth[int(h)]
                rows.append(dict(source=kind,criterion=method,Tref_K=temp,threshold=threshold,
                    displacement_offset_km=rad,lead_h=int(h),n_candidates=len(lis),found=int(p is not None),
                    lat=p[0] if p else "",lon=p[1] if p else "",field_value=p[2] if p else "",
                    neighbour_gap=p[3] if p else "",distance_to_best_km=float(distance(y,x,*p[:2])) if p else ""))
        if (method=="pressure" and (temp,threshold)==(290.,1.)) or (method=="vorticity" and threshold==1.):
            for h,lis in zip(hrs,cs,strict=True):
                y,x,_=truth[int(h)]
                ds=sorted((float(distance(y,x,*p[:2])),p) for p in lis)
                closest=ds[0] if ds else None
                near.append(dict(source=kind,criterion=method,lead_h=int(h),best_lat=y,best_lon=x,
                    nearest_candidate_km=closest[0] if closest else "",lat=closest[1][0] if closest else "",
                    lon=closest[1][1] if closest else "",n_candidates_750km=sum(dist<=750 for dist,p in ds),
                    gridpoint_floor_km=float(np.min(distance(y,x,lat[:,None],lon[None,:])))))
    return rows,near

def main():
    out=BASE/"results";out.mkdir(exist_ok=True)
    rows,near=[],[]
    for file,key,kind in (("direct","analysis","ERA5"),("direct","model","GCM_direct"),("nudged","model","GCM_nudged")):
        with np.load(BASE/"data"/(file+".npz")) as d:
            r,n=experiment(d,kind,key);rows.extend(r);near.extend(n)
    primary=[r for r in rows if r["threshold"]==1 and r["displacement_offset_km"]==650 and
             (r["Tref_K"]==290 or r["criterion"]=="vorticity")]
    for name,v in (("sensitivity",rows),("primary",primary),("near_best_track_for_diagnosis_only",near)):
        write_table(out/(name+".csv"),v)
    for r in primary:
        if r["lead_h"] in (0,24,48):
            print(r["source"],r["criterion"],r["lead_h"],r["lat"],r["lon"],r["distance_to_best_km"])
if __name__=="__main__":
    main()
