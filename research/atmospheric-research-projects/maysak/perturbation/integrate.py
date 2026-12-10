"""One-time surface-pressure counterfactual, followed by the real coupled forecast model."""
import argparse,importlib.util,json,sys
from dataclasses import replace
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent))
from track import distance
def main():
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--case",type=Path,required=True)
    p.add_argument("--amp",type=float,required=True);p.add_argument("--width",type=float,required=True)
    a=p.parse_args();out=HERE/"fields";out.mkdir(exist_ok=True)
    spec=importlib.util.spec_from_file_location("upstream_forecast",a.repo.resolve()/"tools/forecast_era5.py")
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    store={};meta={}
    class Enough(Exception):pass
    def run(h,model,state,f):
        assert h==0;g=model.grid;c=model.core;st=state.atmosphere.copy()
        la,lo=np.rad2deg(g.latitude),np.rad2deg(g.longitude)
        w=g.weights[:,None];d=distance(24.91992862994861,123.75,la[:,None],lo[None,:])
        k=np.exp(-.5*(d/a.width)**2);k-=np.mean((w*k).sum(axis=0))/2
        ps=f["surface_pressure"]
        sh=g.analyze(k*a.amp*100/c.reference_pressure)
        actual=g.synthesize(sh)*c.reference_pressure
        st[-1]+=sh
        if a.amp:
            st[c.w]+=c._analyze((actual/c.reference_pressure)*f["humidity"])
            c._positive_water(st[c.w])
        state=replace(state,atmosphere=st)
        after=c.fields(st)
        i,j=np.unravel_index(d.argmin(),d.shape)
        meta.update(amplitude_hpa=a.amp,width_km=a.width,actual_centre_hpa=float(actual[i,j]/100),
            max_abs_delta_ps_hpa=float(abs(actual).max()/100),mean_delta_ps_Pa=float(np.mean((actual*w).sum(axis=0))/2),
            max_abs_q_adjustment_kgkg=float(abs(after["humidity"]-f["humidity"]).max()),
            max_wind_change_at_launch_m_s=float(max(abs(after[n]-f[n]).max() for n in ("u","v"))),
            max_temperature_change_at_launch_K=float(abs(after["temperature"]-f["temperature"]).max()))
        ids=np.where((la>=3)&(la<=65))[0];jds=np.where((lo>=89)&(lo<=172))[0]
        def region(z):return z[np.ix_(ids,jds)]
        store.update(latitude=la[ids],longitude=lo[jds],phi=region(g.synthesize(g.analyze(c.surface_geopotential))),hours=np.arange(0,49,6))
        allf={name:[] for name in ["ps","u850","v850"]}
        for hour in range(0,49,6):
            if hour:
                for step in range(int(21600/model.dt)):state,_=model.advance(state)
            s=c.fields(state.atmosphere);pr=s["surface_pressure"];allf["ps"].append(region(pr))
            for short in ("u","v"):allf[short+"850"].append(region(mod.sigma_to_pressure(s[short],c.sigma,pr,85000)))
        store.update({k:np.stack(v) for k,v in allf.items()})
        raise Enough()
    with np.load(a.case) as d:
        try:mod.forecast(d,21,8,1200,414.,on_daily=run)
        except Enough:pass
    filename=f"delta{int(a.amp):+d}_s{int(a.width)}"
    np.savez_compressed(out/(filename+".npz"),**store)
    (out/(filename+".json")).write_text(json.dumps(meta,indent=2)+"\n")
    print(filename,meta["actual_centre_hpa"])
if __name__=="__main__":main()
