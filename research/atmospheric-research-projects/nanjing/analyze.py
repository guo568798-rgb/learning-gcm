"""Reproduce the Nanjing summer station study offline, using Python and NumPy."""
from __future__ import annotations
import argparse
import calendar
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
NJ = ("CHM00058238", "nanjing_jja_1951_2025.dly", 1951, 2025)
HF = ("CHM00058321", "hefei_jja_1956_2012.dly", 1956, 2012)
METRICS = ["tmax", "tmin", "tmin_minus_tmax", "hot_days", "warm_nights",
           "warm_minus_hot", "joint_days"]
SUPPLEMENT = ["day_ge_33", "day_ge_37", "night_ge_24", "night_ge_26",
              "warm_only", "hot_only", "neither", "warm_longest_run"]

def decode(line, station):
    if len(line) != 269 or line[:11] != station:
        raise ValueError("Unexpected station or record length")
    y, m, el = int(line[11:15]), int(line[15:17]), line[17:21]
    if m not in (6, 7, 8) or el not in ("TMIN", "TMAX"):
        raise ValueError("Unexpected element/month")
    cells = []
    for d in range(1, 32):
        cell = line[21+8*(d-1):21+8*d]
        value, measure, quality, source = int(cell[:5]), *cell[5:]
        if d <= calendar.monthrange(y, m)[1]:
            cells.append((value, measure, quality, source))
        elif value != -9999:
            raise ValueError("Invalid calendar date with a value")
    return (y, m, el), cells

def read_station(spec):
    station, filename, first, last = spec
    rows = {}
    for line in (ROOT / "data" / filename).read_text(encoding="ascii").splitlines():
        key, cells = decode(line, station)
        if key in rows or not first <= key[0] <= last:
            raise ValueError("Duplicate or unexpected year")
        rows[key] = cells
    return rows

def accepted(cell):
    return cell[0] != -9999 and cell[2] == " "

def longest_run(a):
    best = current = 0
    for value in a:
        current = current + 1 if value else 0
        best = max(best, current)
    return best

def event_bounds(daily):
    """Sharp seasonal count bounds if unobserved values obey no extra assumptions."""
    # An inverted pair is discarded together. A valid single variable can still
    # settle the day's marginal event or rule out a joint event.
    evidence = {"hot_days":[], "warm_nights":[], "joint_days":[]}
    for row in daily:
        tx,tn=row["tx_C"],row["tn_C"]
        if tx is not None and tn is not None and tx<tn: tx=tn=None
        h=(tx>=35) if tx is not None else (True if tn is not None and tn>=35 else None)
        w=(tn>=25) if tn is not None else (False if tx is not None and tx<25 else None)
        joint=False if h is False or w is False else (True if h is True and w is True else None)
        for key,val in [("hot_days",h),("warm_nights",w),("joint_days",joint)]:
            evidence[key].append(val)
    return {k:(sum(v is True for v in vs),sum(v is not False for v in vs)) for k,vs in evidence.items()}

def summer(y, records):
    missing = (-9999, " ", " ", " ")
    quality = Counter(); sources = Counter(); pairs = []; daily = []
    info = dict(year=y, valid_tmax=0, valid_tmin=0, quality_rejected=0, inverted=0)
    for m in (6, 7, 8):
        valid_month = 0
        for i in range(calendar.monthrange(y, m)[1]):
            vals = []; cells = []
            for el in ("TMAX", "TMIN"):
                row = records.get((y,m,el))
                cell = row[i] if row else missing
                cells.append(cell)
                if cell[0] != -9999 and cell[2] != " ":
                    info["quality_rejected"] += 1
                    quality[cell[2]] += 1
                if accepted(cell):
                    sources[cell[3]] += 1
                    info["valid_"+el.lower()] += 1
                vals.append((cell[0]/10) if accepted(cell) else None)
            tx, tn = vals
            good = tx is not None and tn is not None and tx >= tn
            if tn is not None and tx is not None and tn > tx:
                info["inverted"] += 1
            if good:
                pairs.append((tx,tn))
                valid_month += 1
            daily.append(dict(date=f"{y}-{m:02d}-{i+1:02d}",tx_C=tx,tn_C=tn,
                              tx_source=cells[0][3].strip(),tn_source=cells[1][3].strip(),
                              pair_ok=int(good)))
        info[f"pairs_m{m}"] = valid_month
    info.update(valid_pairs=len(pairs), source_counts="|".join(f"{s}={v}" for s,v in sorted(sources.items())),
                quality_flags="|".join(f"{s}={v}" for s,v in sorted(quality.items())))
    # Full-season criterion avoids extrapolating frequency from irregular samples.
    info["full_summer"] = int(len(pairs) == 92)
    summary = {key:None for key in METRICS+SUPPLEMENT}
    if len(pairs) == 92:
        tx, tn = np.transpose(pairs)
        hot, warm = tx >= 35, tn >= 25
        summary.update(tmax=float(tx.mean()), tmin=float(tn.mean()),
                     tmin_minus_tmax=float((tn-tx).mean()),
                     hot_days=int(hot.sum()), warm_nights=int(warm.sum()),
                     warm_minus_hot=int(warm.sum()-hot.sum()), joint_days=int((warm&hot).sum()),
                     day_ge_33=int((tx>=33).sum()), day_ge_37=int((tx>=37).sum()),
                     night_ge_24=int((tn>=24).sum()), night_ge_26=int((tn>=26).sum()),
                     warm_only=int((warm&~hot).sum()), hot_only=int((hot&~warm).sum()),
                     neither=int((~hot&~warm).sum()), warm_longest_run=longest_run(warm))
    return {**info,**summary}, daily

def fit(years, values, block=5, draws=5000, seed=58238):
    """Paired, circular moving blocks of OLS residual years, fixed design."""
    x = np.asarray(years, float); v = np.asarray(values, float)
    if len(x) != len(v) or np.any(np.diff(x) != 1) or len(x) <= block:
        raise ValueError("Block sampling needs uninterrupted consecutive summers")
    if v.ndim == 1:
        v = v[:,None]
    x = (x-x.mean())/10
    weights = x/(x@x)
    slope = weights@v
    fitted = v.mean(axis=0)+x[:,None]*slope
    residual = v-fitted
    n = len(x)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(0, draws, 250):
        nb = min(250, draws-len(boot)*250)
        starts = rng.integers(0, n, size=(nb,(n+block-1)//block))
        ids = ((starts[:,:,None]+np.arange(block))%n).reshape(nb,-1)[:,:n]
        boot.append(slope + np.einsum("i,bij->bj",weights,residual[ids],optimize=False))
    bounds = np.percentile(np.vstack(boot),[2.5,97.5],axis=0)
    i,j = np.triu_indices(n,k=1)
    sen = np.median((v[j]-v[i])/(x[j]-x[i])[:,None],axis=0)
    return slope,bounds[0],bounds[1],sen

def table(path, rows):
    rows = list(rows)
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator="\n"); w.writeheader()
        for row in rows:
            w.writerow({k:round(float(v),6) if isinstance(v,(np.floating,float)) else v for k,v in row.items()})

def run(draws=5000):
    from plot_station import make_plot
    out = ROOT/"results"; out.mkdir(exist_ok=True)
    (ROOT/"figures").mkdir(exist_ok=True)
    allstation = {}
    for spec in (NJ, HF):
        station, filename, first,last = spec
        records = read_station(spec)
        days = []; seasons = []; bounds = []
        for y in range(first,last+1):
            season, daily = summer(y,records)
            seasons.append(season); days.extend(daily)
            for k,(lower,upper) in event_bounds(daily).items():
                bounds.append(dict(year=y,metric=k,minimum=lower,maximum=upper,
                                   unknown_days=upper-lower))
        allstation[station] = seasons
        table(out/f"{station}_summers.csv",seasons)
        table(out/f"{station}_daily.csv",days)
        table(out/f"{station}_count_bounds.csv",bounds)
    A,B = allstation[NJ[0]],allstation[HF[0]]
    analyses = []
    def add(label, rows, start,end,keys,block):
        chosen = [r for r in rows if start<=r["year"]<=end and r["full_summer"]]
        if len(chosen)!=end-start+1:
            raise ValueError(f"Missing complete summers for {label}")
        v = [[r[k] for k in keys] for r in chosen]
        slopes,lows,highs,sen=fit([r["year"] for r in chosen],v,block,draws)
        for k,s,l,h,m in zip(keys,slopes,lows,highs,sen):
            analyses.append(dict(station=label,start=start,end=end,years=len(v),metric=k,
                        unit_per_decade="degC" if k in METRICS[:3] else "days",
                        block=block,draws=draws,ols=s,ci_low=l,ci_high=h,theil_sen=m))
    for start,end in [(1956,2007),(1951,2007),(1956,2012),(1951,2012),(1978,2007),(1981,2007)]:
        for block in ([3,5,8] if (start,end)==(1956,2007) else [5]):
            add("Nanjing",A,start,end,METRICS+SUPPLEMENT,block)
    overlap = []
    for b in B:
        a=A[b["year"]-NJ[2]]
        if a["full_summer"] and b["full_summer"]:
            overlap.append(dict(year=b["year"],full_summer=1,**{k:a[k]-b[k] for k in METRICS}))
    for label,rr in [("Hefei",B),("Nanjing_minus_Hefei",overlap)]:
        # 1978 is the first year after the final incomplete Hefei summer.
        add(label,rr,1978,2007,METRICS,5)
    table(out/"trend_sensitivity.csv",analyses)
    table(out/"two_station_summer_differences.csv",overlap)
    # Five summers either side: descriptive contrast, no attribution or homogenization.
    comparison = []
    for metric in METRICS:
        d={}
        for label,rr in [("nanjing",A),("hefei",B),("nanjing_minus_hefei",overlap)]:
            for period,first,last in [("pre",2003,2007),("post",2008,2012)]:
                vals=[r[metric] for r in rr if first<=r["year"]<=last and r["full_summer"]]
                if len(vals)!=5: raise ValueError("Incomplete reference interval")
                d[label+"_"+period] = np.mean(vals)
            d[label+"_change"] = d[label+"_post"]-d[label+"_pre"]
        comparison.append(dict(metric=metric,**d))
    table(out/"relocation_contrast.csv",comparison)
    make_plot(A,B,analyses,ROOT/"figures"/"summer_heat.svg")
    hashes={x[1]:hashlib.sha256((ROOT/"data"/x[1]).read_bytes()).hexdigest() for x in (NJ,HF)}
    (out/"run.json").write_text(json.dumps({"input_sha256":hashes,"seed":58238,"draws":draws,
        "main":[1956,2007],"main_block":5,"numpy":np.__version__},indent=2)+"\n",encoding="utf-8")
    return A,B,analyses

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--draws",type=int,default=5000)
    args=p.parse_args()
    if args.draws<100: p.error("--draws should be at least 100")
    run(args.draws)
