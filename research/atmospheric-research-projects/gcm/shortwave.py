"""Check all remaining resolved nonzero m at T12/16/20 and selected modes at T24."""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
from run import spectrum_job,csvfile

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path(__file__).with_name('results'))
    p.add_argument('--jobs',type=int,default=2)
    a=p.parse_args()
    qs=[(T,5,m,55) for T in (12,16,20) for m in [1,*range(11,T+1)]]
    qs.extend((24,5,m,55) for m in (8,10,12,14,16,18,20))
    out=a.out.resolve();(out/'modes').mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        rec=[]
        for r in pool.map(spectrum_job,[(str(a.source.resolve()),str(out),q) for q in qs]):
            rec.append(r)
            print(r['T'],r['m'],r['growth_d-1'],flush=True)
    csvfile(out/'shortwave.csv',rec)

if __name__=='__main__': main()
