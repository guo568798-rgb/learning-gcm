"""Bracket the preferred inviscid synoptic scale under further vertical refinement."""
import os
for x in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[x]='1'
import argparse,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from high_scan import one
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True,type=Path)
    p.add_argument('--out',type=Path,default=Path(__file__).with_name('results'))
    p.add_argument('--jobs',type=int,default=2);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    tasks=[(str(a.source.resolve()),T,L,m) for T,L,ms in [(64,9,(8,10,11,12,14)),
           (32,13,(5,8,9,10,11,12,14,16,20,24,28)),(32,17,(5,8,9,10,11,12,14,16,20,24,28))]
           for m in ms]
    with (a.out/'vertical_scan.csv').open('w',encoding='utf-8',newline='') as f,ProcessPoolExecutor(max_workers=a.jobs) as ex:
        w=None
        for r in ex.map(one,tasks):
            if w is None:w=csv.DictWriter(f,fieldnames=r);w.writeheader()
            w.writerow(r);f.flush()
