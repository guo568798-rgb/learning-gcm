"""Recompute all experiment tables and figures with Python and NumPy."""
from pathlib import Path
import csv
import json
import platform
import os
from dataclasses import replace,asdict
# Small dense solves can be much slower with dozens of BLAS workers.
# Defaults apply only inside this program; a pre-existing setting is honored.
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
import numpy as np
from ebm import Params,Model

HERE=Path(__file__).resolve().parent


def save(name,records):
    with (HERE/"results"/name).open("w",encoding="utf-8",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(records[0]));wr.writeheader();wr.writerows(records)


def state_at(m,s,seed):
    t=seed.copy()
    for _ in range(25):
        f=m.flux(t,s)
        if np.max(np.abs(f))<1e-8:return t
        t+=np.linalg.solve(m.jac(t,s),-f)
    raise RuntimeError("Fixed forcing Newton solver failed")


def all_at(m,branch,s):
    states=[]
    for (_,a,sa),(_,b,sb) in zip(branch,branch[1:]):
        if min(sa,sb)<=s<max(sa,sb):
            t=state_at(m,s,a+(b-a)*(s-sa)/(sb-sa))
            states.append((t,m.largest_rate(t,s)))
    return sorted(states,key=lambda x:x[0].mean())


def major(folds):
    # Track the cold branch from its cold end to its first turning point.
    # The lowest subsequent local minimum is the last warm/partly glaciated
    # branch that survives a quasistatic decrease; fixed-S holds verify this.
    melt=next(z for z in folds if z["kind"]=="max")
    freeze=min((z for z in folds if z["kind"]=="min"),key=lambda z:z["S"])
    return freeze,melt


def fraction(p,t):
    return float(((1-np.tanh((t-p.Tf)/p.width))/2).mean())


def result_for(m,br,fold):
    return dict(kind=fold["kind"],mean_T_c=fold["m"],solar_wm2=fold["S"],
                ice_proxy=fraction(m.p,fold["T"]),largest_rate_per_year=m.largest_rate(fold["T"],fold["S"]),
                local_residual_max_wm2=float(np.max(np.abs(m.flux(fold["T"],fold["S"])))),
                arc_bracket=fold["arc_bracket"])


def first_cross(t,S,crit,direction):
    y=t.mean(axis=1)
    j=next((j for j in range(1,len(y)) if direction*(y[j]-crit)>=0 and direction*(y[j-1]-crit)<0),None)
    if j is None: raise RuntimeError("Event not reached; increase ramp range")
    frac=(crit-y[j-1])/(y[j]-y[j-1])
    return (j-1)+frac, float(S[j-1]+frac*(S[j]-S[j-1]))


def main():
    (HERE/"results").mkdir(exist_ok=True)
    m=Model(); br=m.branch(); folds=m.folds(br); freeze,melt=major(folds)
    bif=[]; steady=[]
    for i,(mt,T,S) in enumerate(br):
        rate=m.largest_rate(T,S)
        bif.append(dict(order=i,solar_wm2=S,mean_T_c=mt,
                        equator_cell_T_c=float(T[0]),pole_cell_T_c=float(T[-1]),
                        ice_proxy=fraction(m.p,T),largest_rate_per_year=rate,stable=int(rate<0),
                        local_residual_max_wm2=float(abs(m.flux(T,S)).max()),
                        global_residual_wm2=float(m.flux(T,S).mean())))
    save("branches.csv",bif)
    fold_rows=[result_for(m,br,f) for f in folds]
    save("folds.csv",fold_rows)
    for i,(t,r) in enumerate(all_at(m,br,1331)):
        for mu,v in zip(m.mu,t):
            steady.append(dict(state=i+1,solar_wm2=1331,mu=mu,latitude_deg=np.rad2deg(np.arcsin(mu)),
                               T_c=v,mean_T_c=float(t.mean()),rate_per_year=r,stable=int(r<0)))
    save("profiles_at_1331.csv",steady)
    sensitivity=[];grid=[];panel_holds=[]
    for d in (.35,.60,.85):
        for a in (.55,.62,.69):
            p=replace(m.p,D=d,alpha_i=a); mm=Model(p)
            b=br if p==m.p else mm.branch(step=.35)
            zs=folds if p==m.p else mm.folds(b)
            f,z=major(zs)
            local_mins=[zz for zz in zs if zz["kind"]=="min"]
            sensitivity.append(dict(D_wm2K=d,alpha_ice=a,freeze_wm2=f["S"],melt_wm2=z["S"],
                                    width_wm2=z["S"]-f["S"],folds_detected=len(zs),
                                    freeze_mean_T_c=f["m"],melt_mean_T_c=z["m"],
                                    first_min_from_cold_wm2=local_mins[0]["S"],
                                    last_min_from_cold_wm2=local_mins[-1]["S"]))
            for nm,di,qfold in (("freeze",-1,f["S"]),("melt",1,z["S"])):
                cands=[temp for temp,rate in all_at(mm,b,qfold-di*16) if rate<0]
                start=max(cands,key=np.mean) if nm=="freeze" else min(cands,key=np.mean)
                for delta in (-2.,2.):
                    qtest=qfold+delta
                    end=mm.evolve(start,np.full(4000,qtest),.1)[-1]
                    panel_holds.append(dict(D_wm2K=d,alpha_ice=a,event=nm,
                        offset_from_fold_wm2=delta,solar_wm2=qtest,end_T_c=end.mean(),
                        end_ice_proxy=fraction(mm.p,end),end_residual_max_wm2=abs(mm.flux(end,qtest)).max()))
    save("sensitivity.csv",sensitivity)
    save("panel_hold_checks.csv",panel_holds)
    for n in (30,60,90,120,180,240):
        mm=Model(replace(m.p,n=n)); zs=folds if n==m.p.n else mm.folds(mm.branch(step=.35))
        f,z=major(zs);mins=[y for y in zs if y["kind"]=="min"];maxs=[y for y in zs if y["kind"]=="max"]
        grid.append(dict(cells_per_hemisphere=n,freeze_wm2=f["S"],melt_wm2=z["S"],width_wm2=z["S"]-f["S"],
                    folds_detected=len(zs),small_cap_cooling_wm2=mins[-1]["S"] if len(mins)>1 else "",
                    small_cap_warming_wm2=maxs[-1]["S"] if len(maxs)>1 else ""))
    save("grid.csv",grid)
    smoothing=[]
    for n in (90,180):
        for width in (1.,2.,3.,4.,6.):
            mm=Model(replace(m.p,n=n,width=width))
            b=mm.branch(step=.25)
            zz=mm.folds(b);f,z=major(zz)
            eq=all_at(mm,b,1331)
            smoothing.append(dict(cells_per_hemisphere=n,albedo_temperature_width_K=width,
                freeze_wm2=f["S"],melt_wm2=z["S"],number_folds_sampled=len(zz),
                equilibria_at_1331=len(eq),stable_at_1331=sum(e<0 for _,e in eq)))
    save("albedo_smoothing.csv",smoothing)
    holds=[];ramps=[];hist=[]
    # Isolate the large-ice-cap transitions from the small-ice-cap transition.
    for name,direction,Q in (("freeze",-1,freeze["S"]),("melt",1,melt["S"])):
        start=Q-direction*16
        candidates=[t for t,eig in all_at(m,br,start) if eig<0]
        init=max(candidates,key=np.mean) if name=="freeze" else min(candidates,key=np.mean)
        for offset in (-2,2):
            final_s=Q+offset
            t=m.evolve(init,np.full(4000,final_s),dt=.1)
            holds.append(dict(event=name,solar_wm2=final_s,offset_from_fold_wm2=offset,
                        start_T_c=init.mean(),end_T_c=t[-1].mean(),years=400,
                        ice_proxy=fraction(m.p,t[-1]),local_residual_max_wm2=abs(m.flux(t[-1],final_s)).max()))
        for dt in (.1,.05):
            for speed in (.1,.5,2.):
                count=int(np.ceil(130/(dt*speed)))
                solar=start+direction*speed*dt*np.arange(count+1)
                t=m.evolve(init,solar[1:],dt)
                idx,s=first_cross(t,solar,-15,direction)
                ramps.append(dict(event=name,rate_abs_wm2_per_year=speed,dt_years=dt,threshold_mean_T_c=-15.,
                                  crossing_solar_wm2=s,fold_solar_wm2=Q,
                                  signed_offset_wm2=s-Q,years_to_cross=idx*dt))
                if dt==.05:
                    stride=max(1,int(.5/(dt*speed)))
                    end=int(idx)+1
                    for j in range(0,min(end+stride*5,len(t)),stride):
                        hist.append(dict(event=name,rate_abs_wm2_per_year=speed,time_years=j*dt,
                                  solar_wm2=solar[j],mean_T_c=float(t[j].mean())))
    save("fixed_forcing_check.csv",holds);save("ramp_rates.csv",ramps);save("ramp_trajectories.csv",hist)
    summary=dict(parameters=asdict(m.p),major_freeze_wm2=freeze["S"],major_melt_wm2=melt["S"],
               quasi_static_span_wm2=melt["S"]-freeze["S"],full_fold_sequence=fold_rows,
               stable_states_at_1331=[{"mean_T_c":float(t.mean()),"stable":bool(e<0),"rate_per_year":float(e)}
                                      for t,e in all_at(m,br,1331)],
               maximum_local_residual_wm2=max(r["local_residual_max_wm2"] for r in bif),
               maximum_abs_global_residual_wm2=max(abs(r["global_residual_wm2"]) for r in bif),
               python=platform.python_version(),numpy=np.__version__)
    (HERE/"results"/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    from figures import draw
    draw()
    print(json.dumps(summary,ensure_ascii=True,indent=2))


if __name__=="__main__":
    main()
