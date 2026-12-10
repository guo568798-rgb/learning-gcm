"""Run the independent unit-test suites in their own working directories.

python run_checks.py            # offline, no downloads or refitting required
python run_checks.py jet enso   # a selection of projects
"""
from pathlib import Path
import argparse
import hashlib
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT=Path(__file__).resolve().parent
PROJECTS=("jet","enso","ice","atlantic","typhoon")
SNAPSHOTS={
    "atlantic/data/hgt_djf.nc":"2023b8194390343ebeb7d534a6e675ba56e9c8f013cc07a3fb0abadce48efee2",
    "typhoon/data/bst_all.txt":"536c7dbe0b3a253987ca43f3cc6809d87365d9726158868cccc7efe00b6f4405",
}

def check_one(path):
    env=os.environ.copy()
    for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
        env[k]="1"
    p=subprocess.run([sys.executable,"-m","unittest","discover","-v"],cwd=path,env=env,
                     stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    return p.returncode, p.stdout.decode(errors="replace")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projects",nargs="*");args=parser.parse_args()
    selected=args.projects or PROJECTS
    for k in selected:
        if k not in PROJECTS:parser.error("unknown project "+k)
    for f,h in SNAPSHOTS.items():
        if f.split("/")[0] in selected:
            if hashlib.sha256((ROOT/f).read_bytes()).hexdigest()!=h:
                raise SystemExit("data snapshot mismatch: "+f)
    suites=sorted({p.parent for k in selected for p in (ROOT/k).rglob("test_*.py")})
    if not suites:raise SystemExit("no test modules were found")
    with ThreadPoolExecutor(max_workers=3) as pool:
        rs=list(pool.map(check_one,suites))
    for path,(code,log) in zip(suites,rs):
        print(f"\n--- {path.relative_to(ROOT)} ---\n{log.rstrip()}")
    if any(code for code,_ in rs):raise SystemExit(1)

if __name__=="__main__":main()
