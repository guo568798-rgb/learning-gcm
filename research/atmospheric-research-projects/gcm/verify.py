"""Independently check raw eigenpairs, trajectory reductions, heatmaps and run coverage."""
from pathlib import Path
import argparse,csv,json
import numpy as np
from upstream import COMMIT

def rows(p):
    with p.open(encoding='utf-8',newline='') as f: return list(csv.DictReader(f))
def verify(out):
    src=json.loads((out/'provenance.json').read_text())
    if src['source_commit']!=COMMIT: raise AssertionError('Unexpected upstream revision')
    quick=src['mode']=='quick'
    sp=rows(out/'spectra.csv')+([] if quick else rows(out/'shortwave.csv'))
    sums=rows(out/'integration_summary.csv')
    for r in sp:
        T,L,m,U=(int(r[k]) for k in ['T','levels','m','jet_scale_m_s'])
        assert float(r['min_upper_minus_lower_theta_K'])>0
        assert float(r['random_jvp_relative_error'])<1.e-6
        assert float(r['eig_relative_residual'])<1.e-8
        assert float(r['max_abs_tendency_div_s-2'])<1.e-16
        with np.load(out/'modes'/f'T{T}_L{L}_m{m}_U{U}.npz') as z:
            seed=z['seed']; ev=z['eigenvalues_per_second']
            assert seed.shape==(4*L+1,T+1,T+1)
            assert np.isfinite(seed).all() and np.isfinite(ev).all()
            assert np.allclose(ev[0].real*86400,float(r['growth_d-1']),atol=1e-10)
            assert np.all(np.diff(ev.real)<=1e-15)
            assert not np.any(seed[:,0:m]) and not np.any(seed[:,m+1:])
            assert not np.any(seed[3*L:4*L])
    for r in sums:
        traj=rows(out/'trajectories'/(r['run']+'.csv'))
        t=np.array([float(q['day']) for q in traj])
        v=np.array([float(q['wind_rms_m_s']) for q in traj])
        E=np.array([float(q['perturbation_ke_J_m2']) for q in traj])
        assert np.allclose(E,.5*(100000/9.80665)*v**2)
        assert t[0]==0 and t[-1]==float(r['days']) and np.all(np.diff(t)==.25)
        assert abs(v[0]-float(r['init_rms_m_s']))<1e-10
        assert abs(v[-1]-float(r['last_rms_m_s']))<1e-11
        s=float(np.polyfit(t[t<=3],np.log(v[t<=3]),1)[0])
        assert abs(s-float(r['fitted_0_3d_wind_growth_d-1']))<1e-11
        if float(r['init_rms_m_s'])<=.01:
            assert abs(s-float(r['predicted_growth_d-1']))<.001
        assert float(r['max_control_wind_drift_m_s'])<1.e-7
        assert float(r['max_abs_global_mass_relative_error'])<1.e-10
    if not quick:
        assert len(sums)==6 and len(sp)==63
        contrasts=[r for r in sp if r['T']=='16' and r['levels']=='5' and r['m']=='5']
        growth=[float(r['growth_d-1']) for r in sorted(contrasts,key=lambda q:int(q['jet_scale_m_s']))]
        assert len(growth)==4 and abs(growth[0])<1e-7 and np.all(np.diff(growth)>0)
        for T in (12,16,20):
            found={int(r['m']) for r in sp if int(r['T'])==T and r['levels']=='5' and r['jet_scale_m_s']=='55'}
            assert found==set(range(1,T+1))
        with np.load(out/'nonlinear_maps.npz') as maps:
            ny,nx=len(maps['lat_deg']),len(maps['lon_deg'])
            for day in (0,2,4,6,8):
                p=maps[f'ps_anom_hPa_d{day}'];temp=maps[f'T_anom_K_d{day}']
                assert p.shape==(ny,nx) and temp.shape==(5,ny,nx)
                assert np.isfinite(p).all() and np.isfinite(temp).all()
                w=np.polynomial.legendre.leggauss(ny)[1]/2
                assert abs(w@p.mean(axis=1))<1e-7
        disc=rows(out/'time_step_spectrum.csv')
        for h in (900,1800):
            d=[r for r in disc if int(r['dt_s'])==h and float(r['asselin_filter'])==.06][0]
            measured=[r for r in sums if r['T']=='16' and int(r['dt_s'])==h and float(r['init_rms_m_s'])==.01][0]
            assert float(d['mode_overlap'])>.9999
            assert abs(float(d['discrete_growth_d-1'])-float(measured['fitted_0_3d_wind_growth_d-1']))<1e-4
    print(f'PASS: {len(sp)} modal configurations, {len(sums)} control/perturbed pairs.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=Path(__file__).with_name('results'))
    verify(p.parse_args().results)
