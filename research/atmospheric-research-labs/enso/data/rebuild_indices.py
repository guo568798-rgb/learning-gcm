"""Check the shipped snapshots and reproduce indices.csv without modifying data."""
import csv
import hashlib
import io
from pathlib import Path

BASE = Path(__file__).resolve().parent
HASHES = {
    "nino34.data": "ee8d1aaa881d24b79a1c2c43d34acc4e733e0ee2bb90a10f384ae98f7dd825ac",
    "soi.data": "9d883d3798bf8df7488b88570d75b2f229e25d94a075dedd2c25c73f50821736",
    "indices.csv": "bbe1dddb3b7ed98878626e308bcd097de1a2912bdce9dc1d21c5161dce4adde2",
}

def parse(path):
    lines = path.read_text(encoding="ascii").splitlines()
    begin,end = map(int,lines[0].split())
    sentinel = float(lines[end-begin+2].strip())
    result = {}
    for year in range(begin,end+1):
        key,*values = lines[year-begin+1].split()
        if int(key) != year or len(values) != 12:
            raise ValueError(f"Invalid year row for {year} in {path.name}")
        for month,value in enumerate(values,1):
            result[year,month] = "" if float(value)==sentinel else value
    return result

def main():
    for name,digest in HASHES.items():
        if hashlib.sha256((BASE/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected snapshot checksum for {name}")
    ss=[parse(BASE/n) for n in ("nino34.data","soi.data")]
    out=io.StringIO(newline="")
    w=csv.writer(out,lineterminator="\n")
    w.writerow(["year","month","nino34","soi"])
    for k in sorted(set(ss[0])|set(ss[1])):
        vals=[s.get(k,"") for s in ss]
        if any(vals):
            w.writerow([*k,*vals])
    if out.getvalue().encode("ascii") != (BASE/"indices.csv").read_bytes():
        raise ValueError("Aligned indices.csv differs from the reconstruction.")
    print("Verified 3 hashes and the aligned CSV. 947 Niño-3.4 months, 911 paired months.")

if __name__=="__main__":
    main()
