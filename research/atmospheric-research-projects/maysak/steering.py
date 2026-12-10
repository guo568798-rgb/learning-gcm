"""Forward trajectories from available GCM environment winds. Uses JMA only at launch and for scoring."""
from pathlib import Path
import math
import numpy as np
from track import BASE,R,SEED,best_track,distance,write_table

def move(y,x,u,v,seconds):
    if not np.isfinite(u+v):return float("nan"),float("nan")
    b=math.atan2(u,v); d=math.hypot(u,v)*seconds/(1000*R)
    p,l=math.radians(y),math.radians(x)
    q=math.asin(np.clip(math.sin(p)*math.cos(d)+math.cos(p)*math.sin(d)*math.cos(b),-1,1))
    m=l+math.atan2(math.sin(b)*math.sin(d)*math.cos(p),math.cos(d)-math.sin(p)*math.sin(q))
    return math.degrees(q),math.degrees(m)%360

def pressure_weights(p):
    p=np.array(p,dtype=float)
    if len(p)<2 or not np.all(np.diff(p)<0):raise ValueError("decreasing pressure required")
    dp=-np.diff(p)
    return np.r_[dp,0]/(2*sum(dp))+np.r_[0,dp]/(2*sum(dp))

def annulus(lat,lon,u,v,point,rin,rout):
    d=distance(*point,lat[:,None],lon[None,:])
    mask=(d>=rin)&(d<=rout)&np.isfinite(u)&np.isfinite(v)
    # Gaussian latitude bands are almost equally spaced here. Use exact per-band
    # quadrature weights reconstructed from the full T21 global latitude set.
    nodes,weights=np.polynomial.legendre.leggauss(32)
    eq_lat=np.rad2deg(np.arcsin(nodes)); ids=np.abs(lat[:,None]-eq_lat).argmin(axis=1)
    if not np.allclose(eq_lat[ids],lat):raise ValueError("expected Gaussian T21 subset")
    a=np.broadcast_to(weights[ids,None],mask.shape)[mask]
    if len(a)<4:return float("nan"),float("nan"),len(a)
    return np.average(u[mask],weights=a),np.average(v[mask],weights=a),len(a)

def step_trajectory(d,key,levels,rin,rout,clock,seed=SEED):
    chosen=np.array([list(d["layer_hpa"]).index(p) for p in levels])
    w=pressure_weights(levels) if len(levels)>1 else np.ones(1)
    fields=[np.sum(d[n+"_layer_"+key][:,chosen]*w[None,:,None,None],axis=1) for n in ("u","v")]
    available=d["lead"] if key=="model" else d["analysis_lead"]
    y,x=seed
    result=[]
    for hour in range(0,49,6):
        idx=0 if clock=="frozen_initial" else np.where(available<=hour)[0][-1]
        if not np.isfinite(x+y):
            result.append((hour,float("nan"),float("nan"),float("nan"),float("nan"),0));continue
        u,v,count=annulus(d["latitude"],d["longitude"],fields[0][idx],fields[1][idx],(y,x),rin,rout)
        result.append((hour,y,x,u,v,count))
        y,x=move(y,x,u,v,6*3600)
    return result

def main():
    truth=best_track();rows=[]
    for mode in ("direct","nudged"):
        with np.load(BASE/"data"/(mode+".npz")) as d:
            for kind,key,clock in [(mode+"_timevarying","model","latest"),(mode+"_frozen","model","frozen_initial")]+(
                   [("ERA5_initial_frozen","analysis","frozen_initial"),("ERA5_daily_analysis_replay","analysis","latest")] if mode=="direct" else []):
                for levels in ([850,700,500,300],[850,700,500],[500]):
                    for rin,rout in ((400,1200),(500,1500),(700,1700)):
                        for h,y,x,u,v,n in step_trajectory(d,key,levels,rin,rout,clock):
                            yt,xt,_=truth[h]
                            rows.append(dict(system=kind,levels_hpa="-".join(map(str,levels)),inner_km=rin,outer_km=rout,
                                lead_h=h,lat=y,lon=x,eastward_m_s=u,northward_m_s=v,annulus_cells=n,
                                error_km=float(distance(y,x,yt,xt))))
    out=BASE/"results";out.mkdir(exist_ok=True)
    write_table(out/"steering.csv",rows)
    primary=[r for r in rows if r["inner_km"]==500 and r["levels_hpa"]=="850-700-500-300"]
    write_table(out/"steering_primary.csv",primary)
    for r in primary:
        if r["lead_h"]==48:print(r)
if __name__=="__main__":
    main()
