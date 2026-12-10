"""Test balance by differencing log pressure; audit controls and missing-track handling."""
from pathlib import Path
import csv,json
import numpy as np
D=Path(__file__).resolve().parent

def read(n):return list(csv.DictReader((D/'results'/n).open(encoding='utf8')))
def main():
    summ=read('summary.csv');track=read('track.csv');hour=read('adjustment.csv')
    assert len(summ)==4 and len(track)==72 and len(hour)==56
    tags=['P0W0','P1W0','P0W1','P1W1'];data={};fieldmeta={}
    for tag in tags:
        f=json.loads((D/'fields'/(tag+'.json')).read_text());fieldmeta[tag]=f
        assert f['selected_sigma_wind_reconstruction_max_error_m_s']<1e-10
        assert f['applied_ps_reconstruction_max_error_Pa']<1e-8
        assert f['actual_temperature_change_K']==0 and abs(f['global_mean_pressure_increment_Pa'])<1e-10
        with np.load(D/'fields'/(tag+'.npz')) as z:
            data[tag]={k:z[k] for k in z.files}
            assert list(z['hours'])==[0,1,2,3,4,5,6,12,18,24,30,36,42,48]
            for k in ('ps','u850','v850','div850'):assert z[k].shape==(14,len(z['latitude']),len(z['longitude']))
    p=[data[t]['ps'][0] for t in tags]
    assert np.max(abs(p[0]-p[2]))<1.e-9 and np.max(abs(p[1]-p[3]))<1.e-9
    assert all(x['JMA_error_km']=='' for x in track if x['detected']=='0')
    tr=[x for x in track if x['run']=='P1W1' and x['feature']=='vorticity' and x['hour']=='48'][0]
    assert tr['detected']=='0' and tr['subgrid_JMA_error_km']==''
    # The area-mean subtraction is constant under the radial derivative. Rebuild
    # that constant on the Gaussian globe and then independently difference log(p).
    from integrate import LAT,LON,W,A,distance
    mu,w=np.polynomial.legendre.leggauss(32);la=np.rad2deg(np.arcsin(mu))[:,None];lo=np.arange(64)[None,:]*360/64
    rad=1000*distance(LAT,LON,la,lo)
    avg=(w[:,None]*np.exp(-.5*(rad/W)**2)).sum()/128
    ref=fieldmeta['P1W1'];f0=ref['f0_s_inv'];T=np.array(ref['reference_layer_T_K'])[:,None]
    dist=W*np.array([.3,.6,1,1.5,2.])
    P=lambda r:100000+A*(np.exp(-.5*(r/W)**2)-avg)
    force=-287*T*A*dist/W**2*np.exp(-.5*(dist/W)**2)/P(dist)
    curvature=1/(6371000*np.tan(dist/6371008.8))
    velocity=2*force/(f0+np.sqrt(f0*f0+4*curvature*force))
    h=50.
    dlog=(np.log(P(dist+h))-np.log(P(dist-h)))/(2*h)
    check=float(np.linalg.norm(f0*velocity+curvature*velocity**2-287*T*dlog)/np.linalg.norm(287*T*dlog))
    assert check<1e-7
    validate=json.loads((D/'results'/'validation.json').read_text())
    stats=dict(factorial_cases=4,output_hours_per_case=14,tracking_endpoints_tested=72,
               radial_log_pressure_gradient_step_m=h,n_radii=5,n_levels=8,radial_force_FD_relative_error=check,
               max_sigma_wind_reconstruction_error_m_s=max(x['selected_sigma_wind_reconstruction_max_error_m_s'] for x in fieldmeta.values()),
               max_initial_ps_reconstruction_error_Pa=max(x['applied_ps_reconstruction_max_error_Pa'] for x in fieldmeta.values()),
               archived_control_max_ps_diff_Pa=validate['P0W0_vs_archived_max_abs_ps'],
               archived_pressureonly_max_ps_diff_Pa=validate['P1W0_vs_archived_max_abs_ps'])
    (D/'results'/'checks.json').write_text(json.dumps(stats,indent=2)+'\n');print(stats)
if __name__=='__main__':main()
