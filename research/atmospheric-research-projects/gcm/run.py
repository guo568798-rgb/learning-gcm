"""Rebuild all derivative results using a verified copy of the original core."""
import argparse, csv, json, os, platform
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
from upstream import core_class,COMMIT,BLOBS
from jet import DAY,background,Block,eigensystem,check_jvp,measure,average

def key(q):
    T,L,m,U=q
    return f'T{T}_L{L}_m{m}_U{U}'

def spectrum_job(args):
    root,out,q=args
    out=Path(out)
    Core=core_class(root)
    T,L,m,U=q
    c=Core(truncation=T,levels=L,dissipation_days=np.inf,filter_strength=.06)
    s,stats=background(c,U)
    bl=Block(c,m)
    la,seed,vals,res,J=eigensystem(c,s,bl)
    stats.update({'T':T,'levels':L,'m':m,'jet_scale_m_s':U,'nlat':c.grid.nlat,
                  'nlon':c.grid.nlon,'complex_block_size':bl.n,
                  'growth_d-1':float(la.real*DAY),'frequency_rad_d':float(la.imag*DAY),
                  'phase_speed_deg_east_d':float(-la.imag*DAY*180/np.pi/m),
                  'second_growth_d-1':float(vals[1].real*DAY),'eig_relative_residual':res,
                  'random_jvp_relative_error':check_jvp(c,s,bl,J),
                  'growing_modes_gt_0p01_per_day':int(np.sum(vals.real*DAY>.01))})
    np.savez_compressed(out/'modes'/f'{key(q)}.npz',seed=seed,eigenvalues_per_second=vals)
    return stats

def csvfile(path,records):
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader();w.writerows(records)

def evolve(args):
    root,out,cfg=args
    out=Path(out)
    T,L,m,U,dt,amp,days=cfg
    ident=f'{key(cfg[:4])}_dt{dt}_A{amp:g}_d{days}'
    c=core_class(root)(truncation=T,levels=L,filter_strength=.06,dissipation_days=np.inf)
    base,stats=background(c,U)
    with np.load(out/'modes'/f'{key(cfg[:4])}.npz') as data:
        seed=data['seed'];la=data['eigenvalues_per_second'][0]
    ctrl,cp=base.copy(),None
    x,xp=base+amp*seed,None
    report=[]
    snap={}
    for step in range(int(days*DAY/dt)+1):
        if step*dt%21600==0:
            t=step*dt/DAY
            row=dict(day=t,**measure(c,base,ctrl,x,seed,m))
            row['linear_wind_prediction_m_s']=amp*float(np.exp(la.real*t*DAY))
            report.append(row)
        if cfg==(16,5,5,55,900,1.,8) and step*dt%(2*DAY)==0:
            fc=c.fields(ctrl); f=c.fields(x)
            snap[f'ps_anom_hPa_d{int(t)}']=(f['surface_pressure']-fc['surface_pressure'])/100
            snap[f'T_anom_K_d{int(t)}']=f['temperature']-fc['temperature']
        if step*dt<days*DAY:
            ctrl,cp=c.step(ctrl,cp,dt)
            x,xp=c.step(x,xp,dt)
    csvfile(out/'trajectories'/f'{ident}.csv',report)
    if snap:
        np.savez_compressed(out/'nonlinear_maps.npz',lat_deg=np.rad2deg(c.grid.latitude),
                            lon_deg=np.rad2deg(c.grid.longitude),sigma=c.sigma,**snap)
    t=np.array([v['day'] for v in report])
    take=t<=3
    def slope(series): return float(np.polyfit(t[take],np.asarray(series)[take],1)[0])
    wind=slope(np.log([r['wind_rms_m_s'] for r in report]))
    phase=slope(np.unwrap([r['phase_rad'] for r in report]))
    return {'run':ident,'T':T,'levels':L,'m':m,'jet_scale_m_s':U,'dt_s':dt,
            'init_rms_m_s':amp,'days':days,'predicted_growth_d-1':float(la.real*DAY),
            'fitted_0_3d_wind_growth_d-1':wind,
            'fitted_0_3d_phase_rad_d':phase,'predicted_phase_rad_d':float(la.imag*DAY),
            'last_rms_m_s':report[-1]['wind_rms_m_s'],
            'last_linear_pred_m_s':report[-1]['linear_wind_prediction_m_s'],
            'last_shape_residual_fraction':report[-1]['shape_residual_fraction'],
            'max_control_wind_drift_m_s':max(r['control_wind_drift_rms_m_s'] for r in report),
            'max_abs_global_mass_relative_error':max(abs(r['pressure_mass_relative_drift']) for r in report),
            'minimum_ps_Pa':min(r['minimum_ps_Pa'] for r in report),
            'minimum_T_K':min(r['minimum_T_K'] for r in report)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True,help='checkout containing learning_gcm/')
    p.add_argument('--out',type=Path,default=Path(__file__).with_name('results'))
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--quick',action='store_true',help='one T12/m5 case and control for smoke testing')
    a=p.parse_args()
    if a.jobs<1: p.error('--jobs must be positive')
    root,out=a.source.resolve(),a.out.resolve()
    core_class(root)
    for f in [out,out/'modes',out/'trajectories']: f.mkdir(exist_ok=True,parents=True)
    if a.quick:
        q=[(12,5,5,55)]
        tr=[(12,5,5,55,1800,.01,3)]
    else:
        q=sorted(set([(T,5,m,55) for T in (12,16,20) for m in range(2,11)]
                     +[(16,L,5,55) for L in (3,4,7,9)]
                     +[(16,5,5,U) for U in (0,25,40)]
                     +[(24,5,5,55)]))
        tr=[(T,5,5,55,1800,.01,5) for T in (12,16,20)]
        tr.extend([(16,5,5,55,900,.01,5),(16,5,5,55,1800,.1,5),(16,5,5,55,900,1.,8)])
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        spectra=[]
        for r in ex.map(spectrum_job,[(str(root),str(out),x) for x in q]):
            spectra.append(r)
            print(f"Spectrum T{r['T']} L{r['levels']} m{r['m']} U{r['jet_scale_m_s']} = {r['growth_d-1']:.5f}/day",flush=True)
        csvfile(out/'spectra.csv',spectra)
        summaries=[]
        for r in ex.map(evolve,[(str(root),str(out),x) for x in tr]):
            summaries.append(r); print(r['run'],flush=True)
        csvfile(out/'integration_summary.csv',summaries)
    (out/'provenance.json').write_text(json.dumps({'source_commit':COMMIT,'git_blob_sha1':BLOBS,
                 'python':platform.python_version(),'numpy':np.__version__,'mode':'quick' if a.quick else 'full',
                 'arithmetic':'float64 and complex128','linearization_epsilon':.01,'random_seed_base':1729,
                 'asselin_filter':.06,'explicit_forcing':False,'hyperdiffusion':False,
                 'dry_humidity':0,'surface_geopotential_m2_s2':0,'reference_ps_Pa':100000.},indent=2)+'\n',encoding='utf-8')

if __name__=='__main__': main()
