"""Validate the sibling project's saved tables and its pseudospectral Jacobian.

Run after ../run.py. The verification work in finite_time.py does not need the
main solver. This additional cross-check deliberately exercises its Box.rhs.
"""
from pathlib import Path
import csv, json, math, sys
import numpy as np
import finite_time as f

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from qg import Box

def read(name):
    with (HERE.parent/'results'/name).open(encoding='utf-8',newline='') as fp:
        return list(csv.DictReader(fp))

def direct_convolution():
    # Periodic full-complex grid with retained modes right up to truncation.
    box=Box(15,12)
    rng=np.random.default_rng(84027)
    q=np.fft.fft2(rng.standard_normal((2,12,15)),axes=(-2,-1),norm="forward")
    q*=box.mask
    q[:,0,0]=0
    fast=box.rhs(q,True)-box.rhs(q,False)
    direct=np.zeros_like(q)
    ps=np.zeros_like(q)
    modes=[(j,i,int(box.my[j,i]),int(box.mx[j,i])) for j,i in np.argwhere(box.mask)
           if not (i==j==0)]
    # Layer PV inversion solved as a linear system, independently of Box.invert.
    for iy,ix,my,mx in modes:
        a=(2*math.pi*mx/box.lx)**2+(2*math.pi*my/box.ly)**2
        ps[:,iy,ix]=np.linalg.solve(np.array([[-a-.5,.5],[.5,-a-.5]]),q[:,iy,ix])
    for py,px,mpy,mpx in modes:
        for ry,rx,mry,mrx in modes:
            # p + r = m with true integer indices; NO folding across the grid.
            mx=mpx+mrx; my=mpy+mry
            if 3*abs(mx)>=box.nx or 3*abs(my)>=box.ny:continue
            cross_k=(2*math.pi)**2/(box.lx*box.ly)*(mpx*mry-mpy*mrx)
            direct[:,my%box.ny,mx%box.nx]+=cross_k*ps[:,py,px]*q[:,ry,rx]
    eps=float(np.linalg.norm(fast-direct)/np.linalg.norm(direct))
    energy=float(np.real(np.vdot(ps,direct)))/(np.linalg.norm(ps)*np.linalg.norm(direct))
    enstrophy=[float(np.real(np.vdot(q[i],direct[i]))/(np.linalg.norm(q[i])*np.linalg.norm(direct[i]))) for i in range(2)]
    return eps,energy,enstrophy

def main():
    err=[]
    for r in read('dispersion.csv'):
        k=2*math.pi/(1000*float(r['wavelength_km']))
        σ=f.modal_rate(k,0.,float(r['shear_m_s']))*f.DAY
        err.append(abs(σ-float(r['eigen_growth_per_day'])))
    main_data=json.loads((HERE.parent/'results/summary.json').read_text(encoding='utf-8'))
    ref=json.loads((HERE/'independent-summary.json').read_text(encoding='utf-8'))
    ml=main_data['continuum']; me=ref['baseline_peak']
    werror=abs(ml['lambda_opt_km']-me['wavelength_km'])
    # Terminal linear spectral mode from RK4 vs independent formula.
    r=min(read('single_mode_convergence.csv'),key=lambda t:float(t['dt_nd']))
    k=2*math.pi/(1000*float(r['wavelength_km']))
    σ=f.modal_rate(k,0.,24.)*f.DAY
    cr=f.modes(k,0,24.)[0]
    jac,ec,zc=direct_convolution()
    obj={"dispersion_rows_checked":len(err),"max_abs_eigenrate_difference_per_day":max(err),
         "continuum_fastest_wavelength_difference_km":werror,
         "finest_time_integration_amplitude_growth_error_per_day":abs(float(r['diagnosed_growth_per_day'])-σ),
         "finest_time_integration_phase_speed_error_m_per_s":abs(float(r['diagnosed_speed_m_s'])-cr),
         "pseudospectral_Jacobian_vs_direct_Galerkin_relative_L2":jac,
         "normalized_nonlinear_energy_tendency":ec,
         "normalized_nonlinear_layer_enstrophy_tendencies":zc}
    assert max(err)<1e-10 and werror<0.002
    assert obj["finest_time_integration_amplitude_growth_error_per_day"]<2e-8
    assert obj["finest_time_integration_phase_speed_error_m_per_s"]<4e-7
    assert jac<1e-13 and abs(ec)<1e-13 and max(map(abs,zc))<1e-13
    (HERE/'main-cross-check.json').write_text(json.dumps(obj,indent=2),encoding='utf-8')
    print(json.dumps(obj,indent=2))

if __name__=="__main__":main()
