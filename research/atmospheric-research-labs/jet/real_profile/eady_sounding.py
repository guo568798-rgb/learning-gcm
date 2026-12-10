"""Bulk shear/stability diagnostic on exact observed pressure levels.

The standard zonal Eady proxy and an explicitly labelled local vector-shear
variant are reported separately. No wind interpolation or fitting is needed.
"""
from pathlib import Path
import csv,math
HERE=Path(__file__).resolve().parent
LAYERS=[(850,700),(700,500),(850,500),(700,400),(500,400)]
def wind(direction,speed):
    """Meteorological degrees FROM north, speed in metres per second."""
    a=math.radians(direction);return -speed*math.sin(a),-speed*math.cos(a)
def bulk(lo,hi,latitude):
    # Records ordered by geometric height, with height reported as geopotential metres.
    p0,z0,t0,d0,s0=lo;p1,z1,t1,d1,s1=hi
    if not p0>p1 or not z1>z0:raise ValueError('bad levels')
    dz=z1-z0;theta0=(273.15+t0)*(1000/p0)**(287.05/1004.)
    theta1=(273.15+t1)*(1000/p1)**(287.05/1004.)
    n2=9.80665*(theta1-theta0)/((theta1+theta0)/2*dz)
    u0,v0=wind(d0,s0);u1,v1=wind(d1,s1)
    du=u1-u0;dv=v1-v0;f=2*7.292115e-5*abs(math.sin(math.radians(latitude)))
    out={'thickness_m':dz,'N2_s-2':n2,'delta_vector_m_s':math.hypot(du,dv),'delta_u_m_s':du,'delta_abs_speed_m_s':abs(s1-s0)}
    for name,val in [('vector',math.hypot(du,dv)),('zonal',abs(du)),('speed_only',abs(s1-s0))]:
        out[name+'_day-1']=.31*f*(val/dz)/math.sqrt(n2)*86400 if n2>0 else None
    return out
def read(station):
    with (HERE/'data'/(station+'.csv')).open(newline='',encoding='ascii') as f:
        rows=list(csv.DictReader(f))
    levels={}
    for r in rows:
        names=['pressure_hPa','geopotential height_m','temperature_C','wind direction_degree','wind speed_m/s']
        if any(not r[k].strip() for k in names):continue
        vals=[float(r[k]) for k in names]
        if vals[0] in [850,700,500,400]:levels[vals[0]]=vals
    return float(rows[0]['latitude']),rows[0]['time'],levels
def run():
    results=[]
    for st in ('OUN','BOI'):
        la,time,lv=read(st)
        for a,b in LAYERS:
            assert a in lv and b in lv,'missing observed level'
            results.append(dict(station=st,archive_first_record_utc=time,latitude=la,lower_hPa=a,upper_hPa=b,**bulk(lv[a],lv[b],la)))
    with (HERE/'layer_results.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=results[0].keys());w.writeheader();w.writerows(results)
    for r in results:
        print(r['station'],r['lower_hPa'],r['upper_hPa'],*[round(r[k],3) if r[k] is not None else None for k in ['vector_day-1','zonal_day-1','speed_only_day-1']])
if __name__=='__main__':run()
