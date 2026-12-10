"""Independent propagation and internal consistency checks for the supplied results."""
from optimal import *
import argparse,csv,json,platform

def read(d,name):
    with (d/name).open(newline='',encoding='utf8') as f:return list(csv.DictReader(f))
def test(a):
    d=a.out;g=read(d,'gains.csv');ss=read(d,'sensitivity.csv');ck=read(d,'checks.csv')
    sub=read(d,'subspaces.csv');nl=read(d,'nonlinear.csv');co=read(d,'conserved_control.csv');traj=read(d,'trajectories.csv')
    assert [len(x) for x in (g,ss,ck,sub,nl,co,traj)]==[120,144,120,126,60,10,123]
    for r in g:
        assert float(r['gain_energy'])>=float(r['modal_gain_energy'])*(1-1e-11)
        assert float(r['gain_energy'])>=float(r['second_gain_energy'])*(1-1e-11)
        for t in ('initial','final'):assert abs(sum(float(r[t+'_'+v+'_fraction']) for v in ('KE','T','ps'))-1)<1e-11
    z=[r for r in g if r['background'] in ('isothermal','0')]
    assert max(abs(float(r['modal_alpha_d_inv'])) for r in z)<1e-10
    for r in sub:
        target=next(x for x in g if all(x[k]==r[k] for k in ('T','L','m','background','hours')))
        assert float(r['optimized_energy_gain'])<=float(target['gain_energy'])*(1+1e-10)
    for r in ss:
        assert float(r['optimized_gain_energy'])>=float(r['reference_seed_gain_in_new_norm'])*(1-1.e-10)
    for r in traj:
        if r['hours']=='12':
            target=next(x for x in g if all(x[k]==r[k] for k in ('T','L','m','background','hours')))
            assert abs(float(r['held_12h_optimal_energy_gain'])/float(target['gain_energy'])-1)<1e-10
    ng=[r for r in nl if r['hours']=='12.0' and r['amplitude_m_s_equiv']=='0.002']
    large=[r for r in nl if r['hours']=='12.0' and r['amplitude_m_s_equiv']=='0.05']
    maxN=max(float(r['terminal_discrete_state_relative_error']) for r in ng);assert maxN<1e-6
    assert all(float(r['terminal_discrete_state_relative_error'])<3e-5 for r in large)
    controll=max(abs(float(r['max_energy_gain'])-1) for r in co if r['metric']=='one_layer_invariant')
    assert controll<1e-10
    adj=max(float(r['weighted_adjoint_relative_error']) for r in ck)
    physical=max(float(r['physical_vs_spectral_energy_relative_error']) for r in ck)
    semigroup=max(float(r['semigroup_relative_error']) for r in ck)
    assert max(adj,physical,semigroup)<1e-10
    fc=json.loads((d/'forecast_checks.json').read_text())
    assert fc['relative_gradient_error']<1e-6 and fc['translated_full_nonlinear_state_relative_error']<1e-8
    # Compare the Padé matrix exponential with an independent time-domain
    # implicit midpoint propagation, Richardson-extrapolated to 4th order.
    c,s,b,J=make_case(a.source.resolve(),12,5,2,'15');w=weights(c,b);K=whiten(J,w)
    with np.load(d/'seed_T12_L5_m2_U15_12h.npz') as f:y=w*f['optimal_scaled']
    I=np.eye(b.n)
    def midpoint(n):
        M=np.linalg.solve(I-21600*K/n,I+21600*K/n)
        return np.linalg.matrix_power(M,n)@y
    target=expm(43200*K)@y
    p1,p2=midpoint(2048),midpoint(4096)
    extrap=(4*p2-p1)/3
    err=float(np.linalg.norm(extrap-target)/np.linalg.norm(target));assert err<5e-7
    v=dict(pinned_source_commit=COMMIT,python=platform.python_version(),numpy=np.__version__,
           optimizations=120,metric_variants=144,initial_subspace_cases=126,
           fixed_initial_trajectory_points=123,nonlinear_experiments=6,amplitudes_per_experiment=2,signed_seeds_per_amplitude=2,
           max_semigroup_relative_error=semigroup,max_adjoint_dot_error=adj,max_grid_vs_spectral_energy_error=physical,
           max_small_seed_nonlinear_discrete_tangent_state_error=maxN,max_one_layer_invariant_gain_deviation=controll,
           midpoint_Richardson_vs_Pade_optimal_state_relative_error=err,
           nonlinear_adjoint_gradient_relative_error=fc['relative_gradient_error'],
           nonlinear_longitude_translation_relative_error=fc['translated_full_nonlinear_state_relative_error'])
    (d/'validation.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True,type=Path)
    p.add_argument('--out',type=Path,default=Path(__file__).with_name('results'));test(p.parse_args())
