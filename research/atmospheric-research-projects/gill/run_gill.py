"""Rebuild the forced model, independent validation and free-wave controls."""
from dataclasses import asdict,replace
import argparse,csv,json
from pathlib import Path
import numpy as np
from model import Params,steady,energy,coordinates,project_modes,diagnostics,analytic_symmetric,kelvin_convolution,rk4_fd,packets,switch_off,field
from gridcheck import check
from plots import maps,switches
from controls import beta_controls,stationary_ambiguity
HERE=Path(__file__).resolve().parent
def save(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
def rel(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))
def run(out):
    out.mkdir(exist_ok=True,parents=True);p=Params()
    s,F,res=steady(p);K,R=project_modes(s,p)
    results=[]
    for name,var in [("main",{}),("strong_drag",dict(r=.28,eps=.28)),("weak_drag",dict(r=.07,eps=.07)),
            ("short_zonal",dict(sx=1.50)),("long_zonal",dict(sx=4.0)),
            ("narrow_meridional",dict(sy=.55)),("broad_meridional",dict(sy=1.6)),
            ("north_heating",dict(y0=.85)),("south_heating",dict(y0=-.85)),
            ("fast_cooling",dict(r=.14,eps=.28)),("weak_drag_wider_domain",dict(r=.07,eps=.07,length=96,nx=384))]:
        a=replace(p,**var);v,q,rs=steady(a)
        results.append(dict(case=name,**asdict(a),**diagnostics(v,q,a,rs)))
    save(out/"sensitivity.csv",results)
    maps(out/"steady_response.svg",s,K,R,p)
    x,t,prof,rows=switch_off(K,R,p)
    switches(out/"switch_off.svg",x,t,prof,rows);save(out/"switch_off.csv",rows)
    y=np.linspace(-5,5,101)
    np.savez_compressed(out/"steady_fields.npz",x=coordinates(p),y=y,full=field(s,y),kelvin=field(K,y),rossby_n1=field(R,y),source=field(F,y)[2])
    wave=packets()[3]
    save(out/"free_packets.csv",[dict(mode=i,**d) for i,d in zip(["Kelvin","Rossby_n1"],wave)])
    verts=[]
    for cfg in [dict(nx=96,modes=12),dict(nx=192,modes=12),dict(nx=192,modes=8),dict(nx=192,modes=16)]:
        pp=replace(p,**cfg,sy=.65,y0=.7);sub,_,_=steady(pp)
        high=replace(pp,modes=24,nx=384);ref,_,_=steady(high)
        a=field(sub,y);b=field(ref,y)[:,:,::high.nx//pp.nx]
        verts.append(dict(**cfg,sy=.65,y0=.7,max_reference_nx=384,max_reference_modes=24,field_relative=rel(a,b)))
    save(out/"convergence.csv",verts)
    a0=analytic_symmetric(F,p);kg=kelvin_convolution(F,p)
    rk=rk4_fd(p)
    gr=[check(replace(p,nx=96),ny=64),check(replace(p,nx=192),ny=96),
        check(replace(p,nx=96,modes=18,sy=.75,y0=.6,eps=.22),ny=80)]
    save(out/"grid_validation.csv",gr)
    save(out/"beta_control.csv",beta_controls(p));save(out/"kelvin_ambiguity.csv",stationary_ambiguity())
    q=.85;a,b=[steady(replace(p,y0=sg*q))[0] for sg in [1,-1]]
    mirror=a*((-1.)**np.arange(p.modes))[None,None,:]*np.array([1,-1,1])[None,:,None]
    scale=dict(c_mps=16.,beta_per_m_s=2.28e-11)
    L=np.sqrt(scale["c_mps"]/scale["beta_per_m_s"]);T=L/scale["c_mps"]
    scale.update(deformation_km=L/1000,equatorial_time_days=T/86400,
                 drag_efold_days=T/86400/p.r,chosen_depth_m=16**2/9.81)
    summary=dict(base=results[0],scales=scale,closed_form_rel=rel(a0,s),green_kelvin_rel=rel(kg,K[:,2,0]),
           independent_x_rk4_rel=rel(rk,s),mirror_north_south_rel=rel(b,mirror),
           switch_kelvin_displacement=rows[60]["displacement"],switch_rossby_displacement=rows[-1]["displacement"],
           switch_final_energy_fraction=rows[-1]["energy_ratio"],free_packet=wave,
           finite_grid_component_max_high=max(gr[1][i] for i in ["relative_u","relative_v","relative_h"]))
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))
if __name__=="__main__":
    pp=argparse.ArgumentParser(description=__doc__);pp.add_argument("--out",type=Path,default=HERE/"outputs")
    run(pp.parse_args().out)
