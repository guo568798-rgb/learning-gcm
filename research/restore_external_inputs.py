"""Restore selected upstream inputs in a local copy of the v2 atmospheric labs.

Use --cached DIR to read previously downloaded provider originals without a network.
No credentials are used. The recorded research snapshot is verified before use.
"""
import argparse
import csv
import hashlib
import io
import json
import struct
import sys
from datetime import date
from pathlib import Path
from urllib.request import Request, urlopen


def get(url, cached):
    if cached:
        return (cached / url.rsplit("/", 1)[-1]).read_bytes()
    request = Request(url, headers={"User-Agent": "atmospheric-research-labs/1.0 (educational replication)"})
    with urlopen(request, timeout=60) as response:
        return response.read()


def save(path, payload, expected=None):
    if expected and hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"Source differs from the archived snapshot for {path.name}; nothing written to this path.")
    if path.exists() and path.read_bytes() != payload:
        raise FileExistsError(f"Local changes at {path}; move that file before retrying.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    print(f"Restored {path}")


def as_csv(fields, rows, ending="\n"):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore", lineterminator=ending)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def stations(root, cached):
    sys.path.insert(0, str(root / "nanjing"))
    from analyze import NJ, HF, read_station, summer
    from verify_source import cut
    receipt = json.loads((root/"nanjing/results/run.json").read_text(encoding="utf-8"))["input_sha256"]
    for spec in (NJ, HF):
        station, filename, first, last = spec
        url = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/all/" + station + ".dly"
        payload = cut(get(url, cached), spec)
        save(root/"nanjing/data"/filename, payload, receipt[filename])
        obs = read_station(spec)
        daily = [r for year in range(first, last+1) for r in summer(year, obs)[1]]
        save(root/"nanjing/results"/f"{station}_daily.csv", as_csv(list(daily[0]), daily))
        if spec == NJ:
            covered = [r for r in daily if 1979 <= int(r["date"][:4]) <= 2007]
            save(root/"subseasonal/data/nanjing_daily.csv", as_csv(["date","tn_C","pair_ok"], covered, ending="\r\n"))


def mjo(root, cached):
    receipt = json.loads((root/"subseasonal/source_audit.json").read_text(encoding="utf-8"))
    bydate = {}
    for line in get(receipt["source"], cached).decode("ascii", errors="replace").splitlines():
        cols = line.split()
        if len(cols)<5 or len(cols[0]) != 4 or not cols[0].isdigit():
            continue
        year, month, dd = map(int, cols[:3])
        if 1979 <= year <= 2007 and month in (6,7,8):
            day = date(year, month, dd)
            if day in bydate:
                raise ValueError(f"Duplicate upstream date {day}")
            bydate[day] = cols[3:5]
    canonical = b"".join(d.isoformat().encode("ascii")+struct.pack(">dd", *map(float, cols)) for d,cols in sorted(bydate.items()))
    if len(bydate) != receipt["daily_rows_checked"] or hashlib.sha256(canonical).hexdigest() != receipt["canonical_values_sha256"]:
        raise ValueError("BoM data do not match the date and value receipt; no RMM files written.")
    for start in range(1979, 2008, 5):
        end = min(start+4, 2007)
        rows = [dict(date=dt.isoformat(), rmm1=v[0], rmm2=v[1]) for dt,v in sorted(bydate.items()) if start<=dt.year<=end]
        save(root/"subseasonal/data"/f"rmm_{start}_{end}.csv", as_csv(["date","rmm1","rmm2"],rows))


def satellites(root, cached):
    receipt = json.loads((root/"volcano/results/summary.json").read_text(encoding="utf-8"))["raw_input_sha256"]
    for ch in ("TLS", "TLT"):
        url = f"https://data.remss.com/msu/monthly_time_series/RSS_Monthly_MSU_AMSU_Channel_{ch}_Anomalies_Land_and_Ocean_v04_0.txt"
        lines = get(url,cached).decode("ascii").splitlines()
        header = next(i for i,line in enumerate(lines) if line.lower().split()[:2] == ["year","mon"])
        vals = [line for line in lines if len(line.split())>=11 and line.split()[0].isdigit() and 1979 <= int(line.split()[0]) <= 2011]
        if len(vals) != 396:
            raise ValueError(f"Expected 396 months for {ch}, got {len(vals)}")
        base = lines[header:header+2] + vals
        key = f"RSS_{ch}.txt"
        # Preserve original spacing. Some servers keep trailing blank columns.
        variants = ["\n".join(f(line) for line in base)+"\n" for f in (lambda s:s,str.rstrip)]
        save(root/"volcano/data"/key, next((v.encode("ascii") for v in variants if hashlib.sha256(v.encode("ascii")).hexdigest()==receipt[key]),variants[0].encode("ascii")),receipt[key])


def profile(root, cached):
    filename = "58238_2014071112_uwyo.txt"
    url = "https://raw.githubusercontent.com/hhuangwx/tutorial_ipynb/5e97fa15d3c330efbdb1302a6fd766cdec6a2083/data/" + filename
    raw = get(url,cached)
    ref = next(r["local_sha256"] for r in csv.DictReader((root/"sounding/profile_qc.csv").read_text(encoding="utf-8-sig").splitlines()) if r["station"]=="Nanjing")
    variants = [raw,raw.replace(b"\r\n",b"\n"),raw.replace(b"\r\n",b"\n").rstrip(b"\n")+b"\n"]
    save(root/"sounding"/filename,next((b for b in variants if hashlib.sha256(b).hexdigest()==ref),raw),ref)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path, help="directory containing the nanjing, subseasonal, sounding and volcano labs")
    p.add_argument("--cached",type=Path,help="use provider filenames already saved locally")
    p.add_argument("groups",nargs="*",help="stations, mjo, satellites, profile; defaults to all")
    args=p.parse_args()
    tasks = {"stations":stations,"mjo":mjo,"satellites":satellites,"profile":profile}
    for key in args.groups or tasks:
        if key not in tasks: p.error(f"unknown group: {key}")
        tasks[key](args.root.resolve(),args.cached)
