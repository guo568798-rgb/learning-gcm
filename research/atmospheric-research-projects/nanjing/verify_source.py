"""Re-cut a canonical subset from an official .dly file, locally or via HTTPS."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen
from analyze import NJ,HF,ROOT

def cut(full,spec):
    station,_,first,last=spec
    found=[]
    for r in full.decode("ascii").splitlines():
        if r.startswith(station) and first<=int(r[11:15])<=last and r[15:17] in ("06","07","08") and r[17:21] in ("TMIN","TMAX"):
            # Only final flag blanks may have been trimmed by the text display.
            if not 266<=len(r)<=269: raise ValueError("Invalid raw record length")
            found.append(r.ljust(269))
    if not found: raise ValueError("No source records found")
    return ("\n".join(sorted(found))+"\n").encode("ascii")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("station",choices=["nanjing","hefei"])
    p.add_argument("--local",type=Path,help="already downloaded official full station .dly")
    args=p.parse_args();spec=NJ if args.station=="nanjing" else HF
    if args.local:
        raw=args.local.read_bytes()
    else:
        url="https://www.ncei.noaa.gov/pub/data/ghcn/daily/all/"+spec[0]+".dly"
        with urlopen(url,timeout=40) as f: raw=f.read()
    got=cut(raw,spec); saved=(ROOT/"data"/spec[1]).read_bytes()
    print("retrieved  ",hashlib.sha256(got).hexdigest(),"rows",len(got.splitlines()))
    print("archived   ",hashlib.sha256(saved).hexdigest(),"rows",len(saved.splitlines()))
    if got!=saved: raise SystemExit("Different snapshot or data error; archive not overwritten")
    print("Identical canonical fixed-width subset")
