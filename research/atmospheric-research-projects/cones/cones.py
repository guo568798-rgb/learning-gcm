"""Historical error radii for a WNP statistical trajectory model. Requires NumPy."""
import csv
import gzip
import io
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
LEADS=(12,24,48,72)
Q=2/3
NAMES=("slow_straight","slow_turning","fast_straight","fast_turning","unresolved")
FEATURES=("season","year","storm","end","issue","lead","speed","turn","error")


def bearing(lat1,lon1,lat2,lon2):
    p,q=np.radians(lat1),np.radians(lat2)
    dl=np.radians(lon2-lon1)
    return np.degrees(np.arctan2(np.sin(dl)*np.cos(q),np.cos(p)*np.sin(q)-np.sin(p)*np.cos(q)*np.cos(dl)))


def arc(lat1,lon1,lat2,lon2):
    p,q=np.radians(lat1),np.radians(lat2)
    a=np.sin((q-p)/2)**2+np.cos(p)*np.cos(q)*np.sin(np.radians(lon2-lon1)/2)**2
    return 12742.0176*np.arcsin(np.sqrt(np.clip(a,0,1)))


def kinematics(p12,l12,p6,l6,p0,l0):
    d1=arc(p12,l12,p6,l6);d2=arc(p6,l6,p0,l0)
    # Both directions live in the tangent plane at the -6 h fix.
    incoming=bearing(p6,l6,p12,l12)+180.
    outgoing=bearing(p6,l6,p0,l0)
    change=np.abs((outgoing-incoming+180.)%360.-180.)
    return (d1+d2)/12.,np.where(np.minimum(d1,d2)>=10.,change,np.nan)


def group(speed,turn,cut_speed=20.,cut_turn=30.):
    return np.where(np.isfinite(turn),2*(speed>=cut_speed).astype(int)+(turn>=cut_turn).astype(int),4)


def empirical_radius(a):
    a=np.asarray(a)
    if not len(a): raise ValueError("Empty calibration group")
    k=(2*len(a)+2)//3-1
    return float(np.partition(a,k)[k])


def weighted_radius(x,w):
    ix=np.argsort(x)
    weights=np.asarray(w)[ix]; cum=np.cumsum(weights)
    return float(np.asarray(x)[ix][np.searchsorted(cum,Q*cum[-1],side="left")])


def estimate(y,storm,equal_storm):
    if not equal_storm: return empirical_radius(y)
    _,inv,n=np.unique(storm,return_inverse=True,return_counts=True)
    return weighted_radius(y,1./n[inv])

def pinball(y,r):
    return np.maximum(Q*(y-r),(1-Q)*(r-y))


def read():
    with gzip.open(HERE/"data/hindcasts.csv.gz","rt",encoding="utf-8") as f:
        records=list(csv.DictReader(f))
    def col(k,dtype=float): return np.array([r[k] for r in records],dtype=dtype)
    def times(k):return np.array([r[k].replace(" ","T") for r in records],dtype="datetime64[h]")
    s,t=kinematics(*(col(k) for k in ("lat12","lon12","lat6","lon6","lat0","lon0")))
    season=col("season",int)
    return dict(season=season,storm=col("storm_id",str),end=times("storm_end_utc"),issue=times("issue_utc"),
                lead=col("lead_h",int),speed=s,turn=t,error=col("error_km"))


def masks(d,year,lead,window):
    same=d["lead"]==lead
    cutoff=np.datetime64(f"{year:04d}-01-01T00","h")
    valid=d["issue"]+d["lead"].astype("timedelta64[h]")
    prior=(d["season"]>=year-window)&(d["season"]<year)&(d["end"]<cutoff)&(valid<cutoff)
    return same&prior, same&(d["season"]==year)


def apply(d,window=5,cut_speed=20.,cut_turn=30.,first=2010,last=2022,mode="primary"):
    groups=group(d["speed"],d["turn"],cut_speed,cut_turn)
    u=np.full(len(groups),np.nan);c=u.copy();audit=[]
    for year in range(first,last+1):
        for lead in LEADS:
            hist,test=masks(d,year,lead,window)
            if not np.any(test):continue
            base=estimate(d["error"][hist],d["storm"][hist],mode=="storm_equal")
            u[test]=base
            assert not (set(d["storm"][hist]) & set(d["storm"][test]))
            for g,label in enumerate(NAMES):
                train=hist&(groups==g)
                n=int(train.sum());ns=len(set(d["storm"][train]))
                fallback=g==4 or n<60 or ns<20
                r=base if fallback else estimate(d["error"][train],d["storm"][train],mode=="storm_equal")
                if mode=="partial_pool" and g!=4 and ns>=4:
                    y1=d["error"][train];y0=d["error"][hist]
                    r=weighted_radius(np.r_[y1,y0],np.r_[np.ones(len(y1)),np.full(len(y0),40./len(y0))])
                    fallback=False
                idx=test&(groups==g); c[idx]=r
                audit.append(dict(year=year,lead_h=lead,group=label,history_years=window,n_history=int(hist.sum()),
                  storms_history=len(set(d["storm"][hist])),latest_storm_end=str(d["end"][hist].max()),
                  latest_valid_time=str((d["issue"][hist]+np.timedelta64(lead,"h")).max()),
                  n_group=n,storms_group=ns,n_test=int(idx.sum()),fallback_to_uniform=int(fallback),
                  uniform_radius_km=round(base,5),conditional_radius_km=round(r,5)))
    return u,c,groups,audit


def write(name,rows):
    rows=list(rows)
    hdr=list(rows[0])
    s=io.StringIO(newline="")
    w=csv.DictWriter(s,fieldnames=hdr,lineterminator="\n")
    w.writeheader();w.writerows(rows)
    if str(name).endswith(".gz"): (OUT/name).write_bytes(gzip.compress(s.getvalue().encode("utf-8"),mtime=0))
    else:(OUT/name).write_text(s.getvalue(),encoding="utf-8")


def measures(y,u,c):
    hu=(y<=u).astype(float);hc=(y<=c).astype(float)
    lu=pinball(y,u);lc=pinball(y,c)
    return np.column_stack((hu,hc,hc-hu,u,c,c-u,lu,lc,lc-lu))


METRICS=("uniform_cover","conditional_cover","cover_delta","uniform_radius_km","conditional_radius_km","radius_delta_km",
         "uniform_pinball_km","conditional_pinball_km","pinball_delta_km")


def clustered_metrics(values,storms,seasons,repeats=2500,seed=821):
    # Pooled origin-weighted estimands. Sample storms within genesis year in matched pairs.
    sid,inv=np.unique(storms,return_inverse=True)
    denom=np.bincount(inv)
    sums=np.stack([np.bincount(inv,weights=m) for m in values.T],axis=1)
    sy=np.empty(len(sid),dtype=int);sy[inv]=seasons
    rng=np.random.default_rng(seed)
    ds=np.zeros(repeats);vs=np.zeros((repeats,len(METRICS)))
    for y in np.unique(sy):
        idx=np.flatnonzero(sy==y)
        draw=rng.choice(idx,size=(repeats,len(idx)),replace=True)
        ds+=denom[draw].sum(axis=1);vs+=sums[draw].sum(axis=1)
    boot=vs/ds[:,None]
    means=values.mean(axis=0)
    lo,hi=np.quantile(boot,[.025,.975],axis=0)
    return {k:round(float(v),6) for i,label in enumerate(METRICS) for k,v in
            ((label,means[i]),(label+"_lo",lo[i]),(label+"_hi",hi[i]))}


def summarize(d,u,c,groups):
    overall=[];strata=[];yearly=[]
    for l in LEADS:
        good=np.isfinite(c)&(d["lead"]==l)
        for g in range(-1,len(NAMES)):
            idx=good if g==-1 else good&(groups==g)
            if not np.any(idx):continue
            vals=measures(d["error"][idx],u[idx],c[idx])
            result=dict(lead_h=l,group="all" if g==-1 else NAMES[g],n=int(idx.sum()),storms=len(set(d["storm"][idx])),
                        **clustered_metrics(vals,d["storm"][idx],d["season"][idx],seed=14000+10*l+g))
            (overall if g==-1 else strata).append(result)
        for y in np.unique(d["season"][good]):
            idx=good&(d["season"]==y)
            vals=measures(d["error"][idx],u[idx],c[idx]).mean(axis=0)
            yearly.append(dict(year=int(y),lead_h=l,n=int(idx.sum()),storms=len(set(d["storm"][idx])),
                               **{k:round(float(v),5) for k,v in zip(METRICS,vals)}))
    return overall,strata,yearly


def run():
    OUT.mkdir(exist_ok=True);d=read();u,c,g,a=apply(d)
    write("calibration_audit.csv",a)
    sel=np.flatnonzero(np.isfinite(c))
    write("test_cases.csv.gz",(dict(season=int(d["season"][i]),storm_id=d["storm"][i],issue_utc=str(d["issue"][i]),lead_h=int(d["lead"][i]),
        speed_kmh=round(d["speed"][i],5),turn_degrees="" if not np.isfinite(d["turn"][i]) else round(d["turn"][i],5),
        group=NAMES[g[i]],error_km=d["error"][i],uniform_radius_km=u[i],conditional_radius_km=c[i]) for i in sel))
    overall,strata,yearly=summarize(d,u,c,g)
    write("summary.csv",overall);write("subgroups.csv",strata);write("by_year.csv",yearly)
    rows=[]
    for name,window,s,t in (("primary",5,20,30),("three_years",3,20,30),("ten_years",10,20,30),
                            ("speed15",5,15,30),("speed25",5,25,30),("turn20",5,20,20),("turn45",5,20,45)):
        a1,b1,g1,logs=(u,c,g,a) if name=="primary" else apply(d,window,s,t)
        for l in LEADS:
            ix=np.isfinite(b1)&(d["lead"]==l)
            v=measures(d["error"][ix],a1[ix],b1[ix]).mean(axis=0)
            fallback=sum(z["n_test"] for z in logs if z["lead_h"]==l and z["fallback_to_uniform"])
            rows.append(dict(setting=name,history_years=window,speed_cut_kmh=s,turn_cut_deg=t,lead_h=l,n=int(ix.sum()),fallback_cases=fallback,
                         **{k:round(float(x),6) for k,x in zip(METRICS,v)}))
    write("sensitivity.csv",rows)
    alt=[]
    for mode in ("primary","partial_pool","storm_equal"):
        su,sc,sg,_=(u,c,g,a) if mode=="primary" else apply(d,mode=mode)
        for l in LEADS:
            for gg in [-1,0,1,2,3,4]:
                ix=np.isfinite(sc)&(d["lead"]==l)
                if gg>=0: ix=ix&(sg==gg)
                vals=measures(d["error"][ix],su[ix],sc[ix])
                alt.append(dict(mode=mode,lead_h=l,group="all" if gg<0 else NAMES[gg],n=int(ix.sum()),
                                **{k:round(float(v),6) for k,v in zip(METRICS,vals.mean(axis=0))}))
    write("pooling_and_weighting.csv",alt)
    joint={}
    for i in sel:
        key=d["storm"][i],str(d["issue"][i]);joint.setdefault(key,[]).append((d["error"][i]<=u[i],d["error"][i]<=c[i]))
    full=np.asarray([np.all(np.asarray(v),axis=0) for v in joint.values() if len(v)==4])
    jj={"same_origin_4_leads":len(full),"all_four_covered_uniform":round(float(full[:,0].mean()),5),
        "all_four_covered_conditional":round(float(full[:,1].mean()),5),"total_cases":len(sel),
        "distinct_test_storms":len(set(d["storm"][sel])),"fallback_case_count":sum(r["n_test"] for r in a if r["fallback_to_uniform"]),
        "bootstrap_repeats":2500,"bootstrap_unit":"whole storm, resampled within genesis season, fitted radii held fixed"}
    (OUT/"experiment.json").write_text(json.dumps(jj,indent=2)+"\n",encoding="utf-8")
    print(jj)
    for r in overall:print(r["lead_h"],*[r[k] for k in METRICS])


if __name__=="__main__":
    run()
