"""Check all archived RMM values, optionally against a locally downloaded official .txt."""
import argparse
import hashlib
import json
import struct
from datetime import date
from pathlib import Path
from verify_backtest import ROOT,load


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bom",type=Path,help="official rmm.74toRealtime.txt already downloaded")
    a=p.parse_args()
    archived,_=load(ROOT/"data")
    receipt=json.loads((ROOT/"source_audit.json").read_text(encoding="utf-8"))
    data=b"".join(d.isoformat().encode("ascii")+struct.pack(">dd",*v) for d,v in sorted(archived.items()))
    digest=hashlib.sha256(data).hexdigest()
    if len(archived)!=receipt["daily_rows_checked"] or digest!=receipt["canonical_values_sha256"]:
        raise ValueError("Archived RMM values differ from the official cross-check receipt")
    print(len(archived),"archived pairs match the recorded SHA-256",digest)
    if a.bom:
        seen={}
        for ln in a.bom.read_text(encoding="ascii",errors="replace").splitlines():
            s=ln.split()
            if len(s)<5 or not s[0].isdigit() or len(s[0])!=4: continue
            d=date(*map(int,s[:3]))
            if d in archived:
                if d in seen: raise ValueError(f"Duplicate official row {d}")
                seen[d]=tuple(map(float,s[3:5]))
        if seen!=archived:
            miss=set(archived)-set(seen)
            differ=[k.isoformat() for k in seen if seen[k]!=archived[k]]
            raise ValueError(f"Official source changed or incomplete. Missing {len(miss)}, different {differ[:10]}")
        print(len(seen)*2,"numeric values independently agree with the supplied BoM file.")


if __name__=="__main__": main()
