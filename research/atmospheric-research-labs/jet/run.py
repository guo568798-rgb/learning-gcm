"""Run the wavelength, independent time integration and nonlinear experiments."""
from __future__ import annotations
import csv,json,struct,zlib
from math import pi
from pathlib import Path
from dataclasses import replace
import numpy as np
from qg import Params,Box,closed,fastest,phase_modes,window,linear_exact

HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
MODES=((4,0),(3,1),(4,-1),(3,-1),(5,1),(2,2),(6,-2))
INIT_RMS=.15

def write(name,rows):
    with (OUT/name).open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader();writer.writerows(rows)

def basic(p):
    k=fastest(p); band=window(p)
    d=dict(beta_1e11=p.beta_si*1e11,shear_m_s=p.shear_si,
           Q1y_1e11=p.grad[0]*p.uref/p.ld**2*1e11,
           Q2y_1e11=p.grad[1]*p.uref/p.ld**2*1e11,
           instability=bool(band))
    d.update({k:None for k in ("opt_kLd","lambda_opt_km","efold_days","growth_per_day","c_east_m_s","short_cutoff_km","long_cutoff_km")})
    if band:
        c,_,s=closed(k,0,p)
        a,b=band
        d.update(opt_kLd=k,lambda_opt_km=2*pi*p.ld/k/1000,efold_days=p.days/s,
                 growth_per_day=s/p.days,c_east_m_s=c*p.uref,
                 short_cutoff_km=2*pi*p.ld/b/1000,long_cutoff_km=2*pi*p.ld/a/1000 if a else None)
    return d

def registry():
    p=Params(); rows=[]; sweep=[]
    for beta in (0.,.8e-11,1.6e-11,2.4e-11):
        for shear in (0.,8.,12.,16.,20.,24.,32.,40.):
            pp=replace(p,beta_si=beta,shear_si=shear); rows.append(basic(pp))
    for shear in (12,16,20,24,32):
        pp=replace(p,shear_si=shear)
        for w in np.geomspace(2500,13000,260):
            k=2*pi*p.ld/(w*1000); c,D,s=closed(k,0,pp); eig,_=phase_modes(k,0,pp)
            sweep.append(dict(shear_m_s=shear,wavelength_km=w,kLd=k,
                              growth_per_day=s/p.days,eigen_growth_per_day=k*np.max(eig.imag)/p.days,
                              mean_of_phase_speeds_m_s=c*p.uref,c_branch1_east_m_s=eig[0].real*p.uref,
                              c_branch2_east_m_s=eig[1].real*p.uref))
    write("parameter_sweep.csv",rows);write("dispersion.csv",sweep)
    return basic(p),float(max(abs(r["growth_per_day"]-r["eigen_growth_per_day"]) for r in sweep)),sweep

def one_wave():
    p=Params();b=Box(nx=24,ny=12,p=p)
    q0=b.initial([(4,0)],velocity_rms=.15); k=b.kx[0,4]
    c,D,g=closed(k,0,p); summary=[]; traces=[]
    for ndt in (.4,.2,.1,.05):
        q=q0.copy(); ts=np.arange(round(8/ndt)+1)*ndt
        coef=[];err=[]
        for j,t in enumerate(ts):
            z=q[0,0,4]; coef.append(z)
            target=q0[0,0,4]*np.exp((g-1j*k*c)*t)
            err.append(abs(z/target-1))
            if ndt==.1:
                traces.append(dict(day=t*p.days,amplitude=abs(z),phase_rad=np.angle(z),theory_amplitude=abs(target)))
            if j<len(ts)-1: q=b.step(q,ndt,nonlinear=False)
        rate=np.polyfit(ts,np.log(np.abs(coef)),1)[0]
        speed=-np.polyfit(ts,np.unwrap(np.angle(coef)),1)[0]/k*p.uref
        summary.append(dict(dt_nd=ndt,semi_discrete_mode=4,wavelength_km=6000.,
                       diagnosed_growth_per_day=rate/p.days,theory_growth_per_day=g/p.days,
                       diagnosed_speed_m_s=speed,theory_speed_m_s=c*p.uref,
                       terminal_complex_relative_error=err[-1]))
    write("single_mode_convergence.csv",summary);write("single_mode_trace.csv",traces)
    return summary

def transform_png(z,cap):
    # Diverging blue--off-white--rust field with a common symmetric color range.
    v=np.clip(z/cap,-1,1); white=np.array([250,248,240])
    a=np.maximum(-v,0)[:,:,None];b=np.maximum(v,0)[:,:,None]
    rgb=np.rint((1-a-b)*white+a*np.array([31,74,123])+b*np.array([171,58,28])).astype("uint8")[::-1]
    h,w=rgb.shape[:2]
    def ck(tag,data):
        return struct.pack(">I",len(data))+tag+data+struct.pack(">I",zlib.crc32(tag+data)&0xffffffff)
    return b"\x89PNG\r\n\x1a\n"+ck(b"IHDR",struct.pack(">2I5B",w,h,8,2,0,0,0))+ck(b"IDAT",zlib.compress(b"".join(b"\0"+r.tobytes() for r in rgb)))+ck(b"IEND",b"")

def run_box(nx,days=14,sample=.5,step=.025,snap=False):
    b=Box(nx,nx//2);p=b.p;q=b.initial(MODES,velocity_rms=INIT_RMS);q0=q.copy()
    E0=b.eddy_energy(q); rows=[]; fields={}; t=0.; total_steps=0; max_cfl=0.
    initmask=np.max(abs(q0),axis=0)>1e-12
    for day in np.arange(0,days+1e-8,sample):
        target=day/p.days
        if target>t:
            n=max(1,int(np.ceil((target-t)/step-1e-11))); dt=(target-t)/n
            for _ in range(n):
                q=b.step(q,dt)
            total_steps+=n
        t=target;d=b.diagnostics(q)
        lin=linear_exact(b,q0,t); elu=b.eddy_energy(lin)
        diff=b.eddy_energy(q-lin)/d["energy"]
        new=-.5*(b.invert(q).conj()*q).real.sum(axis=0)
        speed=np.fft.ifft2(1j*np.stack((-b.ky*b.invert(q),b.kx*b.invert(q))),axes=(-2,-1),norm="forward").real
        # Diagnostic (not a formal stability or convergence proof).
        cfl=step*(np.max(abs(speed[0]+b.u))*nx/b.lx+np.max(abs(speed[1]))*(nx//2)/b.ly)
        max_cfl=max(max_cfl,cfl)
        rows.append(dict(nx=nx,ny=nx//2,day=float(day),energy_m2_s2=d["energy"]*p.uref**2,
                    linear_energy_m2_s2=elu*p.uref**2,ke_m2_s2=d["ke"]*p.uref**2,
                    ape_m2_s2=d["ape"]*p.uref**2,instant_conversion_m2_s2_day=d["conversion"]*p.uref**2/p.days,
                    budget_error_m2_s2_day=d["budget_residual"]*p.uref**2/p.days,
                    new_mode_energy_fraction=float(new[~initmask].sum()/d["energy"]),
                    upper_quarter_energy_fraction=d["upper_quarter_energy_fraction"],
                    nonlinear_vs_linear_energy_norm_error=float(np.sqrt(diff)), advective_cfl_estimate=cfl))
        if snap and np.any(np.isclose(day,[0,5,10,14])):
            # Zero padding of resolved coefficients gives a smooth plotting
            # grid. It adds no model degrees of freedom. Physical units=1e-5/s.
            z=np.zeros((144,288),complex)
            z[b.my%144,b.mx%288]=q[0]
            fields[float(day)]=np.fft.ifft2(z,norm="forward").real*p.uref/p.ld*1e5
    return rows,fields,total_steps

def main():
    OUT.mkdir(exist_ok=True); base,err,sweep=registry(); single=one_wave()
    rows=[]; grids={}; states={}
    for nx in (48,72,96):
        r,f,n=run_box(nx,snap=nx==96)
        rows.extend(r);grids[str(nx)]=dict(steps=n,terminal=r[-1],peak_absolute_budget_error=max(abs(x["budget_error_m2_s2_day"]) for x in r),max_cfl=max(x["advective_cfl_estimate"] for x in r))
        states.update(f); print("done",nx,r[-1],flush=True)
    write("nonlinear_diagnostics.csv",rows)
    import base64
    from graphics import plot_dispersion,plot_evolution,field_panel
    plot_dispersion(OUT,sweep,base);plot_evolution(OUT,[r for r in rows if r["nx"]==96])
    tight,_,_=run_box(96,sample=1.,step=.0125)
    write("nonlinear_time_refinement.csv",tight)
    # Each panel has its own color range to show initial disturbances; the
    # separate energy figure uses absolute units for amplitude comparisons.
    bits=[]
    for day,z in states.items():
        cap=float(np.max(abs(z)))
        bits.append((day,cap,base64.b64encode(transform_png(z,cap)).decode("ascii")))
    field_panel(OUT,bits)
    obj=dict(model="two equal layers, inviscid, imposed uniform basic winds",params=vars(Params()),
             domain_km=[24000,12000],wavenumbers=[list(z) for z in MODES],init_rms_m_s=INIT_RMS,
             continuum=base,eigensolver_max_abs_growth_diff_day=err,single_mode=single,grids=grids,
             refined_time_step=tight[-1])
    (OUT/"summary.json").write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")

if __name__=="__main__": main()
