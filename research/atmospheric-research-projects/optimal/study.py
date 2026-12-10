"""Compute finite-time gain, modal benchmarks, adjoint and norm sensitivity checks."""
from optimal import *
import argparse,csv,json
from concurrent.futures import ProcessPoolExecutor
from run import csvfile

def work(input):
    source,out,T,L,m,U=input
    c,s,b,J=make_case(source,T,L,m,U);w=weights(c,b)
    K=whiten(J,w)
    eva=np.linalg.eigvals(K)
    alpha=float(np.max(eva.real))*DAY
    omega=float(np.linalg.eigvalsh((K+K.conj().T)*.5)[-1])*DAY
    results=[];sens=[];checks=[]
    rng=np.random.default_rng(31415);x=(rng.normal(size=b.n)+1j*rng.normal(size=b.n))/w;y=(rng.normal(size=b.n)+1j*rng.normal(size=b.n))/w
    efull=physical_norm(c,b.unpack(x));espec=float(np.linalg.norm(w*x)**2)
    prop=expm(J*10800)
    # Unequal subintervals avoid a tautology from the binary squaring in expm.
    part=expm(J*(2.3*3600))@expm(J*(3.7*3600))
    semi=np.linalg.norm(part-expm(J*21600))/np.linalg.norm(part)
    # Stable small integer powers share the same 3 h matrix across horizons.
    for h in (3,6,12,24,48):
        P=np.linalg.matrix_power(prop,h//3);G,v,fv,G2=top(P,w);mG=float(np.exp(2*alpha*h/24))
        f0=fractions(b,v,w);ff=fractions(b,fv,w)
        # Compute direct (x, P† y)_E and (Px,y)_E using E=diag(w²).
        adj=(P.conj().T@(w*w*y))/(w*w)
        left=np.vdot((w*(P@x)),w*y);right=np.vdot(w*x,w*adj)
        ad=abs(left-right)/(np.linalg.norm(w*(P@x))*np.linalg.norm(w*y))
        # For a real field, an arbitrary zonal translation multiplies a positive
        # m coefficient by a pure phase. Reconstruct the full nonlinear tendency
        # at two directions below; this spectral norm check also tests phase invariance.
        phase=np.exp(.63j)
        fphase=physical_norm(c,b.unpack(phase*v));par=abs(fphase-1.)
        results.append(dict(T=T,L=L,m=m,background=U,hours=h,gain_energy=G,second_gain_energy=G2,
               modal_gain_energy=mG,optimal_over_modal=G/mG,modal_alpha_d_inv=alpha,
               numerical_abscissa_d_inv=omega,initial_KE_fraction=f0[0],initial_T_fraction=f0[1],
               initial_ps_fraction=f0[2],final_KE_fraction=ff[0],final_T_fraction=ff[1],final_ps_fraction=ff[2]))
        if h==12:
            if T==12 and ((U=='0' and m==2) or (U=='15' and m==2) or (U=='55' and m==5)):
                np.savez_compressed(Path(out)/f'seed_T{T}_L{L}_m{m}_U{U}_12h.npz',optimal_scaled=v,final_scaled=fv,
                                    sqrt_weight=w,continuous_energy_gain=G)
            for label,Tr,th,ps in [('reference',300.,1.,1.),('Tref270',270.,1.,1.),('T_half',300.,.5,1.),
                                    ('T_double',300.,2.,1.),('ps_half',300.,1.,.5),('ps_double',300.,1.,2.)]:
                ww=weights(c,b,Tr,th,ps);gg,sv,sf,_=top(P,ww)
                gfix=np.linalg.norm(ww*fv)**2/np.linalg.norm(ww*v)**2
                sens.append(dict(T=T,L=L,m=m,background=U,hours=h,metric=label,Tr_K=Tr,T_multiplier=th,
                                 ps_multiplier=ps,optimized_gain_energy=gg,reference_seed_gain_in_new_norm=float(gfix),
                                 optimal_subspace_overlap_in_reference_norm=float(abs(np.vdot(w*v,w*sv))/np.linalg.norm(w*sv))))
        checks.append(dict(T=T,L=L,m=m,background=U,hours=h,weighted_adjoint_relative_error=float(ad),
                           physical_vs_spectral_energy_relative_error=abs(efull/espec-1.),
                           real_field_phase_energy_abs_error=float(par),semigroup_relative_error=float(semi)))
    return results,sens,checks

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True,type=Path)
    p.add_argument('--out',type=Path,default=Path(__file__).with_name('results'));p.add_argument('--jobs',type=int,default=2)
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    configs=[(12,5,m,U) for U in ('isothermal','0','5','15','55') for m in (1,2,5,8)]
    configs.extend([(16,5,2,'15'),(16,5,5,'55'),(16,9,2,'15'),(16,9,5,'55')])
    rows,sens,checks=[],[],[]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for r,s,c in ex.map(work,[(str(a.source.resolve()),str(a.out.resolve()),*x) for x in configs]):
            rows.extend(r);sens.extend(s);checks.extend(c)
    for n,rec in [('gains.csv',rows),('sensitivity.csv',sens),('checks.csv',checks)]:csvfile(a.out/n,rec)
    print(f'{len(rows)} gains; {len(sens)} sensitivity cases; {len(checks)} checks')
