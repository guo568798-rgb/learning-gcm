"""Target high m in finer inviscid models. These are sampled peaks, not full sweeps."""
import os
for x in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[x]='1'
import argparse,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from tangent import matrix,np,DAY
from sweep import base_at

def one(task):
    root,T,L,m=task;c,s=base_at(root,T,L)
    J=matrix(c,s,m);ev=np.linalg.eigvals(J);la=ev[ev.real.argmax()]
    return dict(T=T,L=L,m=m,growth_per_day=float(la.real*DAY),frequency_rad_per_day=float(la.imag*DAY))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True,type=Path)
    p.add_argument('--jobs',type=int,default=2);p.add_argument('--out',type=Path,default=Path(__file__).with_name('results'))
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    groups=[(64,5,range(20,65,2)),(80,5,range(24,81,2)),(96,5,range(30,97,3)),(64,9,range(16,65,4))]
    tasks=[(str(a.source.resolve()),T,L,m) for T,L,ms in groups for m in ms]
    with (a.out/'high_scan.csv').open('w',encoding='utf-8',newline='') as f,ProcessPoolExecutor(max_workers=a.jobs) as ex:
        w=None
        for r in ex.map(one,tasks):
            if w is None:w=csv.DictWriter(f,fieldnames=r);w.writeheader()
            w.writerow(r);f.flush()
            if r['m']==r['T']: print(r,flush=True)
