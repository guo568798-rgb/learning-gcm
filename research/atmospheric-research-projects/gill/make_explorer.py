"""Build a standalone interactive page backed by 27 solved model experiments."""
from pathlib import Path
from dataclasses import replace
import base64,json
import numpy as np
from model import Params,steady,coordinates,field,project_modes,diagnostics
HERE=Path(__file__).resolve().parent

def run(target=None):
    target=target or HERE/"outputs"/"gill_explorer.html"
    p=Params();x=coordinates(p);ii=np.flatnonzero((x>=-14)&(x<=14))[::2];y=np.linspace(-3.6,3.6,37)
    recs=[];pressure_max=0.;velocity_max=0.
    for ri,r in enumerate((.07,.14,.28)):
        for si,sy in enumerate((.55,1.,1.6)):
            for yi,y0 in enumerate((-.85,0,.85)):
                pp=replace(p,r=r,eps=r,sy=sy,y0=y0);s,Q,res=steady(pp);K,R=project_modes(s,pp);d=diagnostics(s,Q,pp,res)
                modes=[]
                for part in (s,K,R):
                    a=field(part,y)[:,:,ii]
                    sc=a.__abs__().max(axis=(1,2))
                    div=np.where(sc>0,sc,1)
                    enc=np.rint(a/div[:,None,None]*126).astype("i1").tobytes()
                    modes.append(dict(scale=sc.tolist(),bytes=base64.b64encode(enc).decode()))
                    pressure_max=max(pressure_max,sc[2]);velocity_max=max(velocity_max,float(np.max(np.hypot(a[0],a[1]))))
                recs.append(dict(ri=ri,si=si,yi=yi,r=r,sy=sy,y0=y0,modes=modes,
                         energy=d["energy"],K=d["kelvin_energy_fraction"],R=d["rossby1_energy_fraction"],
                         rem=d["rest_energy_fraction"],ke=d["east_kelvin_share"],rw=d["west_rossby1_share"]))
    pack=dict(rows=recs,x=x[ii].tolist(),y=y.tolist(),pmax=pressure_max,vmax=velocity_max)
    data=json.dumps(pack,separators=(",",":"),allow_nan=False)
    template=(HERE/"explorer_template.html").read_text(encoding="utf-8")
    target.parent.mkdir(exist_ok=True,parents=True)
    target.write_text(template.replace("__CASES_JSON__",data),encoding="utf-8")
    print(f"Saved {len(recs)} solved settings; {target.stat().st_size} bytes")
if __name__=="__main__":run()
