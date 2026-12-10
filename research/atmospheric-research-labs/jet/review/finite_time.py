"""Finite-time energy amplification and checks independent of the main QG solver.

Run: python finite_time.py   (requires NumPy, writes only adjacent output files)
All program arguments/internal dimensional variables use SI, unless named otherwise.
"""
from __future__ import annotations
import csv
import json
from pathlib import Path
from math import pi, sqrt
import numpy as np

ROOT = Path(__file__).resolve().parent
DAY = 86400.
RADIUS = 700e3
BETA = 1.6e-11
MEAN_WIND = 15.
BASE_SHEAR = 24.
SUBCRITICAL = 12.
DOMAIN_M = 24000e3


def scalar_system(k, ell, shear, beta=BETA, radius=RADIUS, mean=MEAN_WIND):
    """Return c matrix for barotropic/baroclinic (half-sum/difference) psi, weights."""
    a = k*k + ell*ell
    b = 1./radius**2
    half = shear/2.
    return np.array([[mean-beta/a, half],
                     [half*(a-b)/(a+b), mean-beta/(a+b)]]), np.array([a,a+b])


def modes(k, ell, shear, beta=BETA, radius=RADIUS, mean=MEAN_WIND):
    """Analytic discriminant for phase speed (m/s), independent of layer eigensolver."""
    a = k*k + ell*ell
    b = 1./radius**2
    center = mean - beta/2.*(1./a+1./(a+b))
    discrim = (beta*b/(2*a*(a+b)))**2 + (shear/2.)**2*(a-b)/(a+b)
    return center,discrim


def modal_rate(k,ell,shear,beta=BETA,radius=RADIUS,mean=MEAN_WIND):
    return abs(k)*sqrt(max(0.,-modes(k,ell,shear,beta,radius,mean)[1]))


def propagation(k,ell,shear,t,beta=BETA,radius=RADIUS,mean=MEAN_WIND):
    """Energy-weighted exact propagator from Cayley-Hamilton (including exceptional point)."""
    C,weights = scalar_system(k,ell,shear,beta,radius,mean)
    c0,d = modes(k,ell,shear,beta,radius,mean)
    z = k*t*np.sqrt(complex(d))
    # np.sinc(x/pi)=sin(x)/x, including the z=0 limit.
    T = np.exp(-1j*k*c0*t)*(np.cos(z)*np.eye(2)-1j*k*t*np.sinc(z/pi)*(C-c0*np.eye(2)))
    return np.sqrt(weights[:,None]/weights[None,:])*T


def optimum(k,ell,shear,t,beta=BETA,radius=RADIUS,mean=MEAN_WIND):
    P = propagation(k,ell,shear,t,beta,radius,mean)
    _,s,Vh = np.linalg.svd(P)
    return float(s[0]**2),Vh[0].conj(),float(np.sum(s**2)/2.)


def maximum(func, low, high, n=193):
    """Grid global scan followed by local golden section refinement on the best grid cell."""
    grid = np.linspace(low,high,n)
    i = int(np.argmax([func(x) for x in grid]))
    lo,hi = grid[max(i-1,0)],grid[min(i+1,n-1)]
    c = (sqrt(5.)-1.)/2.
    for _ in range(48):
        left, right = hi-c*(hi-lo),lo+c*(hi-lo)
        if func(left)>func(right):
            hi=right
        else:
            lo=left
    candidates=[float(grid[i]),float((hi+lo)/2.)]
    best=max(candidates,key=func)
    return best,func(best)


def integrate_q_in_layers(k,ell,shear,t,initial_energy_coordinates,dt=300.):
    """Second independent construction in original upper/lower PV coordinates.

    Numerically integrate the two layer PV equations in time with RK4.
    No eigenvectors or exact solution enter this path.
    """
    a=k*k+ell*ell
    F=1./(2*RADIUS**2)
    weights=np.array([a,a+2*F])
    bt,bc=initial_energy_coordinates/np.sqrt(weights)
    psi0=np.array([bt+bc,bt-bc])
    inv=np.linalg.inv(np.array([[-a-F,F],[F,-a-F]]))
    q=np.linalg.solve(inv,psi0)
    winds=np.array([MEAN_WIND+shear/2.,MEAN_WIND-shear/2.])
    qgrad=np.array([BETA+F*shear,BETA-F*shear])
    def dq(v):
        return -1j*k*(winds*v+qgrad*(inv@v))
    n=max(1,int(np.ceil(t/dt))); h=t/n
    for _ in range(n):
        p=dq(q); r=dq(q+0.5*h*p); s=dq(q+0.5*h*r); v=dq(q+h*s)
        q=q+h*(p+2*r+2*s+v)/6.
    p1,p2=inv@q
    return np.sqrt(weights)*np.array([(p1+p2)/2.,(p1-p2)/2.])


def budget(shear,beta=BETA,radius=RADIUS):
    crit=2*abs(beta)*radius**2
    if shear==0 or abs(shear)<=crit:
        return None
    # x=(K Rd)^2. Negative discriminant iff x^2(1-x^2)>(crit/shear)^2/4.
    disc=sqrt(1.-(crit/shear)**2)
    low=((1.-disc)/2.)**.25
    high=((1.+disc)/2.)**.25
    return 2*pi*radius/high/1000.,2*pi*radius/low/1000. if low else float("inf")


def svg(rows,scale,csv_peak,K_sub):
    w,h=770,380; left,right,top,bottom=67,29,68,86
    xmax,ymax=scale
    X=lambda x:left+x*(w-left-right)/xmax
    Y=lambda y:top+(1-y/ymax)*(h-top-bottom)
    elements=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="亚临界风速差下三日最优初始扰动的能量演化">', '<rect width="100%" height="100%" fill="#fff"/>',
              '<g font-family="Arial,Microsoft YaHei,Noto Sans CJK SC,sans-serif" fill="#17352f">',
              '<text x="55" y="25" font-size="19" font-weight="bold">没有指数增长的模态，扰动能量仍能暂时增加</text>',
              f'<text x="55" y="48" font-size="13">两层风速差 12 m/s，纬向波长 {K_sub:.0f} km。实线从同一个初态出发，全程自由演化。</text>']
    for v in np.arange(0,ymax+0.01,2):
        elements+= [f'<path d="M{left} {Y(v):.2f}H{w-right}" stroke="#d9e4de"/>',
                    f'<text x="{left-7}" y="{Y(v)+4:.2f}" font-size="12" text-anchor="end">{int(v)}</text>']
    for v in np.arange(0,xmax+0.01,2):
        elements.append(f'<text x="{X(v):.2f}" y="{h-bottom+17}" text-anchor="middle" font-size="12">{int(v)}</text>')
    for key,col,dash in [('optimal_at_each_time','#aa4d31','7,5'),('fixed_day_3_initial','#00725c','none'),('normal_mode_energy','#5d6d85','2,4')]:
        p=' '.join(f'{X(r["day"]):.2f},{Y(r[key]):.2f}' for r in rows)
        elements.append(f'<polyline points="{p}" fill="none" stroke="{col}" stroke-width="2.7" stroke-dasharray="{dash}"/>')
    elements+= [f'<circle cx="{X(3.):.2f}" cy="{Y(csv_peak):.2f}" r="4" fill="#00725c"/>',
                f'<text x="20" y="178" transform="rotate(-90 20 178)" text-anchor="middle" font-size="13">扰动能量 / 初始能量</text>',
                f'<text x="{w/2}" y="{h-47}" text-anchor="middle" font-size="13">积分时间（天）</text>',
                f'<g font-size="12" transform="translate(0,{h-18})"><path d="M60 -4h27" stroke="#00725c" stroke-width="3"/><text x="92">三日最优的固定初态</text><path d="M265 -4h27" stroke="#aa4d31" stroke-width="3" stroke-dasharray="7,5"/><text x="297">每个时效各自的最优初态</text><path d="M515 -4h27" stroke="#5d6d85" stroke-width="3" stroke-dasharray="2,4"/><text x="547">任一单独的中性模态</text></g></g></svg>']
    (ROOT/'transient-growth.svg').write_text(''.join(elements),encoding="utf-8")


def write_csv(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    bounds=(1800.,18000.)
    k=lambda lam_km:2*pi/(1000*lam_km)
    mode_lam,mode_sig=maximum(lambda lam:modal_rate(k(lam),0.,BASE_SHEAR),*bounds)
    b0_lam,b0_sig=maximum(lambda lam:modal_rate(k(lam),0.,BASE_SHEAR,beta=0.),*bounds)
    analytic_lam=2*pi*RADIUS/(sqrt(sqrt(2.)-1.))/1000.
    analytic_sig=(sqrt(2.)-1.)*abs(BASE_SHEAR/2.)/RADIUS
    wlen,peak=maximum(lambda lam:optimum(k(lam),0.,SUBCRITICAL,3*DAY)[0],*bounds)
    g,z0,g_mean=optimum(k(wlen),0.,SUBCRITICAL,3*DAY)
    z_end_num=integrate_q_in_layers(k(wlen),0.,SUBCRITICAL,3*DAY,z0)
    z_end=propagation(k(wlen),0.,SUBCRITICAL,3*DAY)@z0
    return_day=pi/(k(wlen)*sqrt(modes(k(wlen),0.,SUBCRITICAL)[1]))/DAY
    z_return=propagation(k(wlen),0.,SUBCRITICAL,return_day*DAY)@z0
    opts={}
    for days in [1,3,5]:
        l,s=maximum(lambda lam:optimum(k(lam),0.,SUBCRITICAL,days*DAY)[0],*bounds)
        opts[days]=dict(wavelength_km=l,energy_gain=s)
    # No optimization over wave amplitude; each vertical structure has unit initial energy.
    rows=[]
    for d in np.linspace(0,16,321):
        P=propagation(k(wlen),0.,SUBCRITICAL,d*DAY)
        rows.append(dict(day=float(d),fixed_day_3_initial=float(np.linalg.norm(P@z0)**2),
                         optimal_at_each_time=float(np.linalg.svd(P,compute_uv=False)[0]**2),
                         normal_mode_energy=1.))
    curve=[]
    for wave in np.arange(1800,18001,50):
        curve.append(dict(wavelength_km=wave,subcritical_three_day_optimal_energy_gain=
                          optimum(k(wave),0.,SUBCRITICAL,3*DAY)[0],
                          subcritical_modal_growth_per_day=modal_rate(k(wave),0.,SUBCRITICAL)*DAY,
                          baseline_modal_growth_per_day=modal_rate(k(wave),0.,BASE_SHEAR)*DAY))
    M=range(1,14)
    finite_box=max(M,key=lambda m: modal_rate(2*pi*m/DOMAIN_M,0,BASE_SHEAR))
    box3=max(M,key=lambda m: optimum(2*pi*m/DOMAIN_M,0.,SUBCRITICAL,3*DAY)[0])
    _,w=scalar_system(k(wlen),0,SUBCRITICAL)
    bt,bc=z0/np.sqrt(w)
    ratio=(bt+bc)/(bt-bc)
    r={"parameter_units":"SI except fields explicitly labeled days, per_day, km",
       "F_per_m2":1/(2*RADIUS**2),"Ld_km":RADIUS/1000,"beta":BETA,"Ubar":MEAN_WIND,
       "baseline_deltaU":BASE_SHEAR,"subcritical_deltaU":SUBCRITICAL,"critical_deltaU":2*BETA*RADIUS**2,
       "baseline_unstable_wavelength_band_km_at_l0":budget(BASE_SHEAR),
       "baseline_peak":{"wavelength_km":mode_lam,"sigma_per_day":mode_sig*DAY,"efold_days":1/(mode_sig*DAY),
                         "phase_speed_m_per_s":modes(k(mode_lam),0.,BASE_SHEAR)[0],
                         "box_best_zonal_mode_Lx24000km":finite_box},
       "beta_zero_peak":{"analytic_wavelength_km":analytic_lam,"numeric_wavelength_km":b0_lam,
                         "analytic_sigma_per_day":analytic_sig*DAY,"numeric_sigma_per_day":b0_sig*DAY},
       "subcritical_lambda_range_km":bounds,"subcritical_day_3_optimization":opts[3],
       "subcritical_individual_leads":opts,
       "subcritical_box_m1_to_m13_day3_best_mode":box3,
       "subcritical_box_day3_energy_gain":optimum(2*pi*box3/DOMAIN_M,0.,SUBCRITICAL,3*DAY)[0],
       "optimal_initial_upper_to_lower_psi_magnitude":float(abs(ratio)),
       "optimal_initial_upper_minus_lower_phase_degrees":float(np.angle(ratio,deg=True)),
       "optimal_initial_upper_peak_eastward_displacement_from_lower_km":float(-np.angle(ratio)/k(wlen)/1000.),
       "same_3day_wave_random_isotropic_mean_gain":g_mean,
       "same_3day_wave_first_exact_return_days":return_day,
       "same_3day_optimal_perturbation_at_return_gain":float(np.linalg.norm(z_return)**2),
       "same_3day_wave_RK4_rechecked_gain":float(np.linalg.norm(z_end_num)**2),
       "same_3day_wave_RK4_final_norm_disagreement":float(np.linalg.norm(z_end-z_end_num))}
    assert abs(b0_lam/analytic_lam-1)<2e-7 and abs(b0_sig/analytic_sig-1)<1e-13
    assert np.isclose(np.linalg.norm(z_end_num)**2,g,rtol=1e-7)
    assert np.isclose(np.linalg.norm(z_return)**2,1.,rtol=1e-11)
    assert max(q["subcritical_modal_growth_per_day"] for q in curve)==0.
    assert abs(optimum(k(5900),0.,0.,5*DAY)[0]-1)<1e-12
    assert abs(optimum(k(wlen),0.,SUBCRITICAL,3*DAY,mean=50)[0]-g)<1e-12
    assert np.isclose(peak,opts[3]["energy_gain"])
    write_csv(ROOT/'transient-time.csv',rows);write_csv(ROOT/'transient-wavelength.csv',curve)
    (ROOT/'independent-summary.json').write_text(json.dumps(r,indent=2,allow_nan=False),encoding="utf-8")
    svg(rows,(16,int(np.ceil(max(q['optimal_at_each_time'] for q in rows)))),peak,wlen)
    print(json.dumps(r,indent=2))


if __name__=="__main__":main()
