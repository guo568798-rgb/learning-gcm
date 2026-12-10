"""Verify this extract against official local ASCII downloads; no network required."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from study import ROOT,PRESS,read
from vertical_resolution import LEVELS,profile

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--qbo",type=Path,help="official long qbo.dat, including dates outside this study")
    p.add_argument("--singapore",type=Path,help="official higher-resolution singapore.dat")
    a=p.parse_args()
    w,fl,rows=read();hi=profile()
    raw=b"".join(row.rstrip()+b"\n" for f in sorted((ROOT/"data").glob("qbo_*.dat")) for row in f.read_bytes().splitlines())
    if hashlib.sha256(raw).hexdigest()!="d916c46cb4bfe0f4379035393dff2a54a35ad1d455f8807b56980c7b6dba5661":
        raise ValueError("Normalized long-source snapshot changed")
    print("Long-source 600-month hash verified; high-resolution data contain",hi.size,"values")
    if a.qbo:
        expected={r["month"][2:4]+r["month"][-2:] for r in rows}
        cuts=[r.strip(b"\r\n").rstrip() for r in a.qbo.read_bytes().splitlines()
              if r[:5] in (b"48694",b"48698") and r[6:10].decode("ascii") in expected]
        if b"".join(v+b"\n" for v in cuts)!=raw: raise ValueError("Official qbo.dat differs from the snapshot")
        print("600 official wind rows, including quality flags, agree")
    if a.singapore:
        extracted=np.full_like(hi,np.nan);y=0
        for line in a.singapore.read_text(encoding="ascii",errors="replace").splitlines():
            vals=line.split()
            if len(vals)==1 and len(vals[0])==4 and vals[0].isdigit(): y=int(vals[0]);continue
            if not(1987<=y<=2025) or len(vals)!=13 or not vals[0].isdigit() or int(vals[0]) not in LEVELS: continue
            i=(y-1987)*12;j=LEVELS.index(int(vals[0]))
            if np.isfinite(extracted[i,j]):raise ValueError("Duplicate year/level in official source")
            extracted[i:i+12,j]=np.array(vals[1:],float)*.1
        np.testing.assert_array_equal(extracted,hi)
        print("6,552 official high-resolution wind values agree")

if __name__=="__main__":main()
