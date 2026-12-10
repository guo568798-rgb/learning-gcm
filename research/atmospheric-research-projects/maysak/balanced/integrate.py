"""A matched pressure × cyclonic-wind experiment in the unmodified forecast model."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[name]='1'
from pathlib import Path
import argparse,importlib.util,sys,json,hashlib
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent))
from track import distance
LAT,LON,A,W=24.91992862994861,123.75,-1200.,900000.
HOURS=[0,1,2,3,4,5,6,12,18,24,30,36,42,48]

def vortex(c,f):
    g=c.grid;la=g.latitude[:,None];lo=g.longitude[None,:];y,x=np.deg2rad([LAT,LON])
    rng=1000*distance(LAT,LON,np.rad2deg(la),np.rad2deg(lo))
    ang=rng/(6371.0088e3);sg=np.sin(ang);cg=np.cos(ang);cs=np.cos(la)
    # Center vector projected in the local east/north directions. The outgoing
    # geodesic radial vector is its negative divided by sin(gamma).
    safe=np.where(abs(sg)>1e-8,sg,1.)
    er_e=-np.cos(y)*np.sin(x-lo)/safe
    er_n=-(np.sin(y)*cs-np.cos(y)*np.sin(la)*np.cos(x-lo))/safe
    er_e=np.where(abs(sg)>1e-8,er_e,0);er_n=np.where(abs(sg)>1e-8,er_n,0)
    et_e,et_n=-er_n,er_e
    gauss=np.exp(-.5*(rng/W)**2);w=g.weights[:,None]
    shape=gauss-(w*gauss).sum()/g.nlon/2
    dspec=g.analyze(A*shape/c.reference_pressure)
    delta=g.synthesize(dspec)*c.reference_pressure
    # Environmental horizontally uniform reference T at each sigma level,
    # area-averaged inside one radius of the fixed center at launch.
    local=(rng<=W)*w; local/=local.sum()
    Ts=np.einsum('kij,ij->k',f['temperature'],local)
    f0=2*g.rotation*np.sin(y);kap=np.where((rng>1.)&(ang<np.pi/3),cg/np.maximum(safe*g.radius,1.),0.)
    radial_grad=-A*rng/W**2*gauss
    acc=c.rd*Ts[:,None,None]/(c.reference_pressure+A*shape)*radial_grad
    V=2*acc/(f0+np.sqrt(f0*f0+4*kap*acc))
    V[:,ang>=np.pi/3]=0.
    du,dv=V*et_e,V*et_n
    inc=c._forcing(np.zeros(c.state_shape,dtype=complex),{'u':du,'v':dv})
    uu,vv=c._wind(inc)
    vtan=uu*et_e+vv*et_n;vrad=uu*er_e+vv*er_n
    gx,gy=c._gradient(dspec);prad=(gx*er_e+gy*er_n)*c.reference_pressure
    resolved_acc=c.rd*Ts[:,None,None]*prad/(c.reference_pressure+delta)
    band=((rng>=250e3)&(rng<=1800e3))*w;band/=band.sum()
    def rms(arr):return float(np.sqrt(np.einsum('k,ij,kij->',c.ds,band,arr*arr)))
    residual=rms(f0*V+kap*V*V-acc)/rms(acc)
    filtered=rms(f0*vtan+kap*vtan**2-resolved_acc)/rms(resolved_acc)
    # Using Earth-radius constants from the original pressure experiment (6371.0088 km)
    # vs spectral core (6371.0 km) changes curvature by <1.4e-6 relative.
    latres=rms(2*g.rotation*np.sin(la)*vtan+kap*vtan**2-resolved_acc)/rms(resolved_acc)
    info=dict(reference_layer_T_K=Ts.tolist(),f0_s_inv=float(f0),max_analytic_speed_m_s=float(V.max()),
              max_resolved_speed_m_s=float(np.sqrt(uu**2+vv**2).max()),actual_min_pressure_increment_hPa=float(delta.min()/100),
              global_mean_pressure_increment_Pa=float((delta*w).sum()/g.nlon/2),
              analytic_radial_force_relative_residual=residual,projected_f0_radial_relative_residual=filtered,
              projected_local_f_radial_relative_residual=latres,projected_radial_wind_RMS_m_s=rms(vrad),
              projected_tangential_wind_RMS_m_s=rms(vtan))
    return dspec,delta,inc,rng,info

def run(args):
    repo,case,out,P,V=args;out=Path(out)
    spec=importlib.util.spec_from_file_location('upstream_forecast',Path(repo)/'tools/forecast_era5.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    class Done(Exception):pass
    def start(h,model,state,f):
        assert h==0;c=model.core;g=model.grid;s0=state.atmosphere.copy();s=s0.copy()
        dsp,delta,inc,rng,info=vortex(c,f)
        if P:
            s[-1]+=dsp
            s[c.w]+=c._analyze(delta/c.reference_pressure*f['humidity']);c._positive_water(s[c.w])
        if V:s+=inc
        state=replace(state,atmosphere=s)
        apply=c.fields(s);du0,dv0=c._wind(inc);ap_u=apply['u']-f['u'];ap_v=apply['v']-f['v']
        info.update(actual_applied_peak_sigma_wind_change_m_s=float(np.max(np.hypot(ap_u,ap_v))),
                    selected_sigma_wind_reconstruction_max_error_m_s=float(np.max(np.hypot(ap_u-V*du0,ap_v-V*dv0))),
                    applied_ps_reconstruction_max_error_Pa=float(np.max(abs(apply['surface_pressure']-f['surface_pressure']-P*delta))))
        lat,lon=np.rad2deg(g.latitude),np.rad2deg(g.longitude)
        iy=np.flatnonzero((lat>=3)&(lat<=65));ix=np.flatnonzero((lon>=89)&(lon<=172))
        take=lambda q:q[...,iy[:,None],ix[None,:]]
        local=(rng<=1.6e6)*g.weights[:,None];local/=local.sum()
        tend=c.tendency(s)-c.tendency(s0)
        ua,va=c._wind(tend)
        info.update(pressure_applied=P,wind_applied=V,dt_s=model.dt,steps=144,
          analysis_center_lat=LAT,analysis_center_lon=LON,width_km=W/1000,nominal_amp_hPa=A/100,
          regional_dry_perturbation_accel_rms_m_s_per_hour=float(3600*np.sqrt(np.einsum('k,ij,kij->',c.ds,local,ua**2+va**2))),
          regional_dry_perturbation_ps_tend_rms_hPa_per_hour=float(3600*c.reference_pressure/100*np.sqrt(np.sum(local*c._synthesize(tend[-1])**2))),
          actual_temperature_change_K=float(np.max(abs(c.fields(s)['temperature']-f['temperature']))),
          actual_max_q_change_kgkg=float(np.max(abs(c.fields(s)['humidity']-f['humidity']))))
        fields={'ps':[],'u850':[],'v850':[],'div850':[]}
        for step in range(145):
            if step%3==0 and (hr:=step//3) in HOURS:
                ft=c.fields(state.atmosphere);ps=ft['surface_pressure'];fields['ps'].append(take(ps))
                for nm in ('u','v'):
                    fields[nm+'850'].append(take(mod.sigma_to_pressure(ft[nm],c.sigma,ps,85000)))
                fields['div850'].append(take(mod.sigma_to_pressure(c._synthesize(state.atmosphere[c.d]),c.sigma,ps,85000)))
            if step<144:state,_=model.advance(state)
        tag=f'P{P}W{V}';np.savez_compressed(out/(tag+'.npz'),latitude=lat[iy],longitude=lon[ix],hours=HOURS,
              phi=take(g.synthesize(g.analyze(c.surface_geopotential))),**{k:np.stack(a) for k,a in fields.items()})
        (out/(tag+'.json')).write_text(json.dumps(info,indent=2)+'\n')
        raise Done()
    with np.load(case) as data:
        try:mod.forecast(data,21,8,1200,414.,on_daily=start)
        except Done:pass
    return (P,V)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True);p.add_argument('--case',type=Path,required=True)
    p.add_argument('--jobs',type=int,default=2);p.add_argument('--out',type=Path,default=HERE/'fields')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);meta=json.loads((HERE.parent/'data'/'direct.json').read_text())
    sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
    assert sha(a.case)==meta['case_input_sha256'] and sha(a.repo/'tools'/'forecast_era5.py')==meta['upstream_script_sha256']
    (a.out/'provenance.json').write_text(json.dumps({k:meta[k] for k in ('upstream','upstream_script_sha256','case_input_sha256','start_utc')},indent=2)+'\n')
    tasks=[(str(a.repo.resolve()),str(a.case.resolve()),str(a.out.resolve()),P,V) for P,V in [(0,0),(1,0),(0,1),(1,1)]]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for tag in ex.map(run,tasks):print(tag,flush=True)
