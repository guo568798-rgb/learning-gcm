"""Compare horizontal/vertical resolution with fixed physical hyperdiffusivity."""
import os
for x in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[x]='1'
import argparse,csv,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from tangent import matrix,damping,np,Block,DAY
from jet import background,check_jvp
from upstream import core_class,COMMIT

@lru_cache(maxsize=2)
def base_at(source,T,L):
    c=core_class(source)(T,L,dissipation_days=np.inf)
    base,_=background(c)
    return c,base

def compute(args):
    source,T,L,m=args
    c,s=base_at(source,T,L)
    J=matrix(c,s,m); n=len(J); idx=np.diag_indices(n)
    err=check_jvp(c,s,Block(c,m),J) if m in (5,round(T*.67)) or m==T else None
    rows=[]
    for tag,ref,rate in [('inviscid',20,0.),('fixed_0.1',20,.1),('fixed_1',20,1.),
                         ('cutoff_0.5',T,.5)]:
        op=J.copy();op[idx]-=damping(c,m,ref,rate)
        eig=np.linalg.eigvals(op)
        la=eig[np.argmax(eig.real)]
        rows.append(dict(T=T,L=L,m=m,diffusion=tag,reference_degree=ref,
                         amplitude_decay_at_ref_per_day=rate,
                         growth_per_day=float(la.real*DAY),frequency_rad_per_day=float(la.imag*DAY),
                         free_core_random_JVP_relative_error=err if err is not None else ''))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True,type=Path);p.add_argument('--jobs',default=2,type=int)
    p.add_argument('--out',type=Path,default=Path(__file__).with_name('results'))
    p.add_argument('--quick',action='store_true')
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    TL=[(T,5) for T in (12,16,20,24,32,40,48)]+[(T,9) for T in (20,32,40)]
    tasks=[(str(a.source.resolve()),T,L,m) for T,L in TL for m in range(1,T+1)]
    if a.quick: tasks=[(str(a.source.resolve()),16,5,m) for m in (5,11,16)]
    path=a.out/('quick_scan.csv' if a.quick else 'scan.csv')
    with path.open('w',encoding='utf-8',newline='') as f,ProcessPoolExecutor(max_workers=a.jobs) as ex:
        w=None
        for records in ex.map(compute,tasks):
            if w is None: w=csv.DictWriter(f,fieldnames=records[0]); w.writeheader()
            w.writerows(records);f.flush()
            r=records[0]
            if r['m']==r['T']: print(f"T{r['T']} L{r['L']} all m complete",flush=True)
    print(path,flush=True)

if __name__=='__main__': main()
