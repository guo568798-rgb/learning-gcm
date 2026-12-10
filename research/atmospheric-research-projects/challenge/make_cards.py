"""Optional provenance rebuild. Learners do not need NumPy or adjacent files."""
import csv,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"sounding"))
import parcel as p
import numpy as np
meta={}
for name in ("Nanjing","Norman"):
    obs=p.read(name)
    s,curve=p.diagnose(obs,depth=75)
    env=p.prepare(obs,"native","dry")
    tp0,r0=p.mixed(env[0],env[2],env[3],75)
    data=[]
    for pressure,z,t,td in obs:
        i=np.argmin(abs(curve[:,0]-pressure))
        if abs(curve[i,0]-pressure)>1e-6:raise ValueError("Missing measurement level")
        tp=curve[i,2];rp=r0 if pressure>=s["LCL_hpa"] else p.mix(pressure,tp)
        data.append([pressure,round(t-273.15,5),round(p.mix(pressure,td)*1000,7) if np.isfinite(td) else "",
                     round(tp-273.15,7),round(rp*1000,7)])
    with (ROOT/"data"/(name+".csv")).open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(["p_hpa","env_C","env_gkg","parcel_C","parcel_gkg"]);w.writerows(data)
    meta[name]={"lcl_hpa":s["LCL_hpa"],"mixed_depth_hpa":75,"levels":len(data),"source":p.FILES[name]}
(ROOT/"data/metadata.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
