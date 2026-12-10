"""Generate a portable offline map from actual archived fields and diagnostics."""
import csv,json,math
from pathlib import Path
import numpy as np
from track import BASE,p_reduced,vorticity,best_track

def rlist(a):
    return [[round(float(e),2) if np.isfinite(e) else None for e in row] for row in a]

def payload():
    fields={}
    for file,key,name in (("direct","analysis","ERA5"),("direct","model","GCM_direct"),("nudged","model","GCM_nudged")):
        with np.load(BASE/"data"/(file+".npz")) as d:
            p=p_reduced(d["ps_"+key],d["phi_"+key],290)
            w=vorticity(d["u_"+key],d["v_"+key],d["latitude"],d["longitude"])*1e5
            hrs=d["lead"] if key=="model" else d["analysis_lead"]
            fields[name]={str(h):{"pressure":rlist(p[i]),"vorticity":rlist(w[i])} for i,h in enumerate(hrs)}
            lat=d["latitude"].tolist();lon=d["longitude"].tolist();land=rlist(d["land_fraction"])
    with (BASE/"results"/"primary.csv").open(encoding="utf-8") as f:
        points={r["source"]+r["criterion"]+r["lead_h"]:{"lat":float(r["lat"]),"lon":float(r["lon"]),
               "error":round(float(r["distance_to_best_km"]))} for r in csv.DictReader(f) if r["found"]=="1"}
    return dict(lat=lat,lon=lon,land=land,fields=fields,points=points,
                best={str(k):v[:2] for k,v in best_track().items() if 0<=k<=48})

def main():
    t=(BASE/"map_template.html").read_text(encoding="utf-8")
    (BASE/"maysak-map.html").write_text(t.replace("/*DATA*/null",json.dumps(payload(),allow_nan=False,
                  separators=(",",":"))),encoding="utf-8")
if __name__=="__main__":main()
