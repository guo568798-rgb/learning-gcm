"""Cross-check the independent tangent operator and verify the claimed scan coverage."""
import os
for x in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[x]='1'
import argparse,csv,json
from pathlib import Path
from tangent import matrix,Block,np
from sweep import base_at
from jet import linear_matrix
from upstream import COMMIT

def read(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True,type=Path)
    here=Path(__file__).resolve().parent
    p.add_argument('--out',type=Path,default=here/'results')
    p.add_argument('--parent-results',type=Path,default=here.parent/'results')
    a=p.parse_args();d=a.out
    raw=read(d/'scan.csv')
    peaks=read(d/'peaks.csv');extra=read(d/'high_scan.csv')+read(d/'vertical_scan.csv')
    pr=read(d/'prolongation.csv'); eady=read(d/'eady.csv')
    assert len(raw)==1136 and len(peaks)==40 and len(extra)==115 and len(pr)==20 and len(eady)==9
    for r in peaks:
        T,L,k=int(r['T']),int(r['L']),r['diffusion']
        subset=[v for v in raw if (int(v['T']),int(v['L']),v['diffusion'])==(T,L,k)]
        assert {int(v['m']) for v in subset}==set(range(1,T+1))
        win=max(subset,key=lambda v:float(v['growth_per_day']))
        assert int(win['m'])==int(r['peak_m']) and abs(float(win['growth_per_day'])-float(r['growth_per_day']))<1e-6
        assert 0<=float(r['top_20pct_degree_ke'])<=1.00000001
    jerrors=[float(r['free_core_random_JVP_relative_error']) for r in raw if
             r['free_core_random_JVP_relative_error'] and r['diffusion']=='inviscid']
    assert max(jerrors)<1e-7
    ref={ (int(v['T']),int(v['levels']),int(v['m'])):float(v['growth_d-1']) for v in
          read(a.parent_results/'spectra.csv')+read(a.parent_results/'shortwave.csv') if int(v['jet_scale_m_s'])==55}
    ds=[abs(float(r['growth_per_day'])-ref[key]) for r in raw if r['diffusion']=='inviscid'
        and (key:=(int(r['T']),int(r['L']),int(r['m']))) in ref]
    assert len(ds)>=50 and max(ds)<1.e-5
    c,s=base_at(str(a.source.resolve()),16,5)
    J=matrix(c,s,5);A=linear_matrix(c,s,Block(c,5));rel=np.linalg.norm(J-A)/np.linalg.norm(J)
    assert rel<1e-7
    # Check the newly introduced matrix-free multi-direction interface independently.
    rng=np.random.default_rng(41);q=rng.normal(size=(len(J),3))+1j*rng.normal(size=(len(J),3))
    bat=np.linalg.norm(matrix(c,s,5,q)-J@q)/np.linalg.norm(J@q)
    assert bat<1e-11
    for r in pr:
        assert float(r['new_degree_acceleration_per_day'])<=float(r['wind_residual_acceleration_per_day'])*(1+1e-12)
    results=dict(upstream_commit=COMMIT,horizontal_vertical_diffusion_m_combinations=len(raw),
                 supplementary_inviscid_combinations=len(extra),total_spectral_cases=len(raw)+len(extra),
                 complete_m_sweeps=len(peaks),prolongation_tests=len(pr),bulk_Eady_estimates=len(eady),
                 finite_difference_random_direction_count=len(jerrors),max_relative_direction_error=max(jerrors),
                 complete_T16_L5_m5_tangent_matrix_relative_difference=float(rel),
                 batched_tangent_application_relative_difference=float(bat),
                 inherited_finite_difference_eigenvalue_comparisons=len(ds),
                 max_overlapping_growth_difference_per_day=max(ds))
    (d/'validation.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(results,indent=2))
if __name__=='__main__':main()
