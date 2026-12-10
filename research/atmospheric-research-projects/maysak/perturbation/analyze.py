"""Score all nine forward integrations with the unmodified main-study feature rules."""
import json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent))
from track import distance,best_track,candidates,vorticity,p_reduced,link,write_table
from subgrid import vertex
def main():
    truth=best_track();rows=[];summ=[];expected={(a,s) for a in [-3,-6,-12,6] for s in [550,900]}|{(0,550)}
    found=set()
    with np.load(HERE.parent/"data/direct.npz") as base:
        for path in sorted((HERE/"fields").glob("*.npz")):
            meta=json.loads(path.with_suffix(".json").read_text());amp,sig=meta["amplitude_hpa"],meta["width_km"];found.add((amp,sig))
            with np.load(path) as a:
                lat,lon,hrs=a["latitude"],a["longitude"],a["hours"]
                for key,name,col in [("u850","u_model","zero_u_diff"),("v850","v_model","zero_v_diff"),("ps","ps_model","zero_ps_diff_Pa")]:
                    if amp==0:
                        dd=np.nanmax(abs(a[key]-base[name]));assert dd<2e-8,(key,dd);meta[col]=float(dd)
                p=p_reduced(a["ps"],a["phi"],290);z=vorticity(a["u850"],a["v850"],lat,lon)*1e5
                region=(lat[:,None]>=18)&(lat[:,None]<=44)&(lon[None,:]>=112)&(lon[None,:]<=144)
                wind_d2=(a["u850"][-1]-base["u_model"][-1])**2+(a["v850"][-1]-base["v_model"][-1])**2
                ok=region&np.isfinite(wind_d2);weight=np.broadcast_to(np.cos(np.deg2rad(lat))[:,None],ok.shape)
                meta["wind_48h_regional_RMS_change_m_s"]=float(np.sqrt(np.average(wind_d2[ok],weights=weight[ok])))
                meta["regional_ps_48h_max_abs_change_hpa"]=float(abs((a["ps"][-1]-base["ps_model"][-1])/100)[region].max())
                start=truth[0];i,j=np.unravel_index(distance(*start[:2],lat[:,None],lon[None,:]).argmin(),p[0].shape)
                meta["eight_neighbour_rise_hpa"]=float(np.min(np.delete(p[0,i-1:i+2,j-1:j+2].ravel(),4))-p[0,i,j])
                for name,fields in (("pressure",p),("vorticity",z)):
                    fixes=link([candidates(f,lat,lon,name,1.) for f in fields],hrs)
                    meta[name+"_n_fix"]=sum(v is not None for v in fixes)
                    for h,pt in zip(hrs,fixes):
                        err=float(distance(*pt[:2],*truth[int(h)][:2])) if pt else ""
                        if h in (0,24,48):meta[name+f"_{h}h_error_km"]=err
                        if h==48 and name=="vorticity" and pt is not None:
                            ind=np.abs(lat-pt[0]).argmin();jnd=np.abs(lon-pt[1]).argmin();sub=vertex(z[-1],lat,lon,ind,jnd)
                            meta["subgrid_48h_vorticity_error_km"]=float(distance(*sub,*truth[48][:2])) if sub else ""
                        rows.append(dict(amplitude_hpa=amp,width_km=sig,lead_h=h,criterion=name,found=pt is not None,
                            lat=pt[0] if pt else "",lon=pt[1] if pt else "",value=pt[2] if pt else "",
                            position_error_km=err))
            summ.append(meta)
    if found!=expected:raise ValueError(f"Missing integrations: {expected-found}")
    head=sorted(set().union(*(set(r) for r in summ)));s=sorted(summ,key=lambda r:(r["width_km"],r["amplitude_hpa"]))
    write_table(HERE/"time_series.csv",rows);write_table(HERE/"summary.csv",[{k:r.get(k,"") for k in head} for r in s])
    for r in s:print(r["amplitude_hpa"],r["width_km"],round(r["actual_centre_hpa"],2),round(r["eight_neighbour_rise_hpa"],2),
                     r["pressure_n_fix"],r["vorticity_48h_error_km"])
if __name__=="__main__":main()
