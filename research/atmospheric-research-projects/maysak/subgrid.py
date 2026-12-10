"""Independent interpolation sensitivity for pre-linked 850-hPa cyclonic maxima."""
import csv
import numpy as np
from track import BASE,vorticity,distance,best_track,write_table

def vertex(a,lat,lon,i,j):
    if i==0 or i+1>=len(lat) or j==0 or j+1>=len(lon):return None
    # Coordinates are actual latitude and longitude offsets normalized to nominal grid spacings.
    dy=(lat[i+1]-lat[i-1])/2;dx=(lon[j+1]-lon[j-1])/2
    y,x=np.meshgrid((lat[i-1:i+2]-lat[i])/dy,(lon[j-1:j+2]-lon[j])/dx,indexing="ij")
    z=a[i-1:i+2,j-1:j+2]
    if not np.all(np.isfinite(z)):return None
    design=np.column_stack([np.ones(9),x.ravel(),y.ravel(),(x*x).ravel(),
                            (x*y).ravel(),(y*y).ravel()])
    coef=np.linalg.lstsq(design,z.ravel(),rcond=None)[0]
    H=np.array([[2*coef[3],coef[4]],[coef[4],2*coef[5]]])
    if np.linalg.eigvalsh(H).max()>=-1e-10:return None
    off=-np.linalg.solve(H,coef[1:3])
    if np.abs(off).max()>.5:return None
    return float(lat[i]+off[1]*dy),float(lon[j]+off[0]*dx)

def main():
    with (BASE/"results"/"primary.csv").open(encoding="utf-8") as f:
        tracks=list(csv.DictReader(f))
    rows=[];bt=best_track()
    for kind,file,key in (("ERA5","direct","analysis"),("GCM_direct","direct","model"),("GCM_nudged","nudged","model")):
        with np.load(BASE/"data"/(file+".npz")) as d:
            lat,lon=d["latitude"],d["longitude"];w=vorticity(d["u_"+key],d["v_"+key],lat,lon)*1e5
            leads=list(d["analysis_lead"] if key=="analysis" else d["lead"])
            for r in tracks:
                if r["criterion"]!="vorticity" or r["source"]!=kind:continue
                h=int(r["lead_h"]); fix=None
                if r["found"]=="1":
                    i=np.abs(lat-float(r["lat"])).argmin();j=np.abs(lon-float(r["lon"])).argmin()
                    fix=vertex(w[leads.index(h)],lat,lon,i,j)
                y,x,_=bt[h]
                rows.append(dict(source=kind,lead_h=h,accepted=int(fix is not None),raw_error_km=r["distance_to_best_km"],
                    sub_lat=fix[0] if fix else "",sub_lon=fix[1] if fix else "",
                    sub_error_km=float(distance(y,x,*fix)) if fix else ""))
    write_table(BASE/"results"/"subgrid_vorticity.csv",rows)
    for r in rows:
        if r["lead_h"] in (0,24,48):print(r)
if __name__=="__main__":main()
