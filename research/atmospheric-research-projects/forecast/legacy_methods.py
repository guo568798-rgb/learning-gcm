"""Western North Pacific track hindcasts: read JMA best-track text, fit, score.

Source: previous local typhoon/track.py, unchanged geometric/model routines.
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
LEADS=(12,24,48,72,96,120)
METHODS=('stationary','motion','clim','learned_motion','combined')
TRAIN,TEST,END=1981,2000,2020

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

def encode_origins(storms,end_year=END):
    rows=[]; misses=Counter()
    for st in storms:
        if not TRAIN<=st.first_year<=end_year:continue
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

