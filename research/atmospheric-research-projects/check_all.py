"""Offline verification. Each lab gets a separate interpreter to avoid module name collisions."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse,os,subprocess,sys

ROOT=Path(__file__).resolve().parent
def run(task):
    folder,args=task
    env=dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    proc=subprocess.run([sys.executable,*args],cwd=ROOT/folder,env=env,stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,encoding="utf-8",errors="replace")
    return folder,args,proc
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--upstream",type=Path,help="also verify optimal and transfer against the actual pinned learning-gcm checkout")
    opt=parser.parse_args()
    unit=[[str(f.parent.relative_to(ROOT)),["-m","unittest","discover","-s",".","-p","test_*.py"]]
          for f in sorted(ROOT.rglob("test_*.py")) if "__pycache__" not in f.parts and "gcm-deps" not in f.parts]
    tasks=[];seen=set()
    for loc,cmd in unit:
        if loc not in seen:tasks.append((loc,cmd));seen.add(loc)
    for loc,name in [("gcm","verify.py"),("gill","verify_gill.py"),("maysak/balanced","verify.py"),("waves","verify.py"),("waves/dispersion","verify_dispersion.py"),("forecast/data","check_jma_transcription.py"),
                    ("forecast/multiyear/data","check_2021.py")]:
        if (ROOT/loc/name).is_file():tasks.append((loc,[name]))
    if opt.upstream:
        for loc,script in (("optimal","verify.py"),("gcm/transfer","validate.py")):
            tasks.append((loc,[script,"--source",str(opt.upstream.resolve())]))
    failed=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for loc,args,p in pool.map(run,tasks):
            print("\n###",loc,*args);print(p.stdout.strip())
            if p.returncode:failed.append((loc,p.returncode))
    if failed:raise SystemExit(f"Failed checks: {failed}")
    print(f"\nAll {len(tasks)} verification commands passed.")
if __name__=="__main__":main()
