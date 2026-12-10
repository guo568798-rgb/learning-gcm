"""April 1 hindcasts of summer heat counts, using previous DJF Niño3.4.

Reproduce from bundled source snapshots with Python 3 and numpy.
"""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
STATIONS={"nanjing":"CHM00058238","hefei":"CHM00058321"}
OUTCOMES=("warm_nights","hot_days","night_ge_24","night_ge_26","day_ge_33","day_ge_37")
PRIMARY=OUTCOMES[:2]
MODEL=("climatology","trend","djf","trend_djf")
SEED=19562007
YEARS=range(1956,2008)


def writecsv(path,rows):
    if not rows: raise ValueError(f"Empty table: {path}")
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load_inputs(datadir):
    series={}
    for loc,code in STATIONS.items():
        with (datadir/f"{code}_summers.csv").open(encoding="utf-8-sig",newline="") as f:
            a={int(r["year"]):r for r in csv.DictReader(f)}
        series[loc]={y:{k:float(a[y][k]) for k in OUTCOMES} for y in YEARS
                     if y in a and a[y]["full_summer"]=="1" and int(a[y]["valid_pairs"])==92}
    monthly={}
    for line in (datadir/"nino34.data").read_text(encoding="utf-8-sig").splitlines():
        s=line.split()
        if len(s)==13 and s[0].isdigit() and len(s[0])==4:
            for m,v in enumerate(s[1:],1):
                v=float(v)
                if abs(v)<50: monthly[(int(s[0]),m)]=v
    winter={y:djf(monthly,y) for y in YEARS}
    return series,winter,monthly


def djf(monthly,y):
    return float(np.mean([monthly[(y-1,12)],monthly[(y,1)],monthly[(y,2)]]))


def predict_one(station,win,y,metric,fit_years):
    fit=np.array(sorted(set(fit_years)&set(station)&set(win)),dtype=int)
    if len(fit)<20 or np.any(fit>=y):
        raise ValueError("Need at least 20 valid prior summers, strictly before initialization")
    year0=float(fit.mean())
    x0=float(np.mean([win[t] for t in fit]))
    I=np.ones(len(fit))
    Y=fit-year0
    X=np.array([win[t]-x0 for t in fit])
    z=np.array([station[t][metric] for t in fit])
    record=dict(year=y,initialization=f"{y}-04-01",winter_djf_c=win[y],n_train=len(fit),
                train_first=int(min(fit)),train_last=int(max(fit)),observed_days=station[y][metric])
    for model in MODEL:
        trend=model in ("trend","trend_djf")
        enso=model in ("djf","trend_djf")
        design=np.column_stack([I]+([Y] if trend else [])+([X] if enso else []))
        parms=np.linalg.lstsq(design,z,rcond=None)[0]
        test=np.array([1.]+([y-year0] if trend else [])+([win[y]-x0] if enso else []))
        # Fixed physical support. No test-period choices or fitted clipping levels.
        raw=float(test@parms)
        record[model]=float(np.clip(raw,0.,92.))
        record[model+"_raw"]=raw
        if model=="trend_djf":
            record["winter_slope_days_per_c"]=float(parms[-1])
            record["trend_days_per_decade"]=float(parms[1]*10)
    return record


def build(series,win,setting):
    # 'common expanding' uses each site's complete historical record but scores
    # both only after they have 20 earlier observations and share summer truth.
    common=set.intersection(*(set(x) for x in series.values()))
    years=sorted(common if setting!="nanjing_earliest" else set(series["nanjing"]))
    result=[]
    for y in years:
        if setting in ("common_expanding","common_matched_history","common_rolling20"):
            if min(sum(t<y for t in x) for x in series.values())<20: continue
        for loc,station in series.items():
            if setting=="nanjing_earliest" and loc!="nanjing": continue
            eligible=sorted(t for t in (common if setting=="common_matched_history" else station) if t<y)
            if len(eligible)<20: continue
            if setting=="common_rolling20": eligible=eligible[-20:]
            for met in OUTCOMES:
                result.append(dict(setting=setting,station=loc,target=met,
                                   **predict_one(station,win,y,met,eligible)))
    return result


def sample_indices(n,block,nrep):
    rg=np.random.default_rng(SEED+block*100+n)
    # Resample paired annual forecast errors jointly, with circular wrap.
    starts=rg.integers(0,n,(nrep,(n+block-1)//block))
    return ((starts[:,:,None]+np.arange(block))%n).reshape(nrep,-1)[:,:n]


def summarize(d,idx):
    obs=np.array([r["observed_days"] for r in d])
    pred={k:np.array([r[k] for r in d]) for k in MODEL}
    err={k:pred[k]-obs for k in pred}
    rmse={k:float(np.sqrt(np.mean(v*v))) for k,v in err.items()}
    mae={k:float(np.mean(np.abs(v))) for k,v in err.items()}
    base=err["trend"]; rich=err["trend_djf"]
    delta=rmse["trend"]-rmse["trend_djf"]
    score=lambda x: np.sqrt((x*x).mean(axis=-1))
    boot=score(base[idx])-score(rich[idx])
    qs=np.quantile(boot,[.00625,.025,.975,.99375])
    return dict(n=len(obs),first_year=d[0]["year"],last_year=d[-1]["year"],
                **{"rmse_"+k:rmse[k] for k in MODEL},**{"mae_"+k:mae[k] for k in MODEL},
                improvement_rmse_days=delta,improvement_mae_days=mae["trend"]-mae["trend_djf"],
                improvement_model_beats_climatology=rmse["climatology"]-rmse["trend_djf"],
                bootstrap_95_low=qs[1],bootstrap_95_high=qs[2],
                bonferroni_98p75_low=qs[0],bonferroni_98p75_high=qs[3],
                fraction_abs_error_improved=np.mean(abs(rich)<abs(base)),
                number_clipped_forecasts=sum(r[k]!=r[k+"_raw"] for r in d for k in MODEL))


def run(datadir,out,nrep=10000):
    stations,winter,monthly=load_inputs(datadir)
    out.mkdir(exist_ok=True,parents=True)
    rows=[]; scores=[]; subs=[]; yearloss=[]
    for setting in ("common_expanding","common_matched_history","common_rolling20","nanjing_earliest"):
        rr=build(stations,winter,setting)
        rows.extend(rr)
        for loc in STATIONS:
            for met in OUTCOMES:
                d=[r for r in rr if r["station"]==loc and r["target"]==met]
                if not d: continue
                for l in ((2,4,6) if setting=="common_expanding" else (4,)):
                    info=summarize(d,sample_indices(len(d),l,nrep))
                    scores.append(dict(setting=setting,station=loc,target=met,block_years=l,**info))
                if setting=="common_expanding" and met in PRIMARY:
                    assert [r["year"] for r in d]==list(range(1980,2008))
                    for seg,subset in [("1980-1993",d[:14]),("1994-2007",d[14:])]:
                        z=summarize(subset,sample_indices(len(subset),4,nrep))
                        subs.append(dict(station=loc,target=met,segment=seg,**z))
                    for r in d:
                        a=(r["trend"]-r["observed_days"])**2
                        b=(r["trend_djf"]-r["observed_days"])**2
                        yearloss.append(dict(station=loc,target=met,year=r["year"],
                                             reduction_in_squared_error_days2=a-b,
                                             winter_djf_c=r["winter_djf_c"],
                                             observed_days=r["observed_days"],baseline_days=r["trend"],
                                             augmented_days=r["trend_djf"]))
    writecsv(out/"forecasts.csv",rows)
    writecsv(out/"skill.csv",scores)
    writecsv(out/"period_sensitivity.csv",subs)
    writecsv(out/"paired_yearly_losses.csv",yearloss)
    writecsv(out/"calendar.csv",[dict(year=y,nanjing_complete=int(y in stations["nanjing"]),
                                      hefei_complete=int(y in stations["hefei"]),winter_djf_c=winter[y],
                                      previous_dec_c=monthly[y-1,12],jan_c=monthly[y,1],feb_c=monthly[y,2])
                                  for y in YEARS])
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(datadir.glob("*")) if p.is_file()}
    (out/"metadata.json").write_text(json.dumps(dict(data_hashes_sha256=hashes,seed=SEED,
        reps=nrep,comparison="rmse(trend) - rmse(trend+DJF); positive favors DJF",
        inputs_earliest="1955-12",main_first_fit_year=1956,main_issue_date="04-01",
        latest_month_per_forecast="February",primary_common_test=[1980,2007],
        python=platform.python_version(),numpy=np.__version__),indent=2)+"\n",encoding="utf-8")
    return scores


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT/"data")
    p.add_argument("--output",type=Path,default=ROOT/"results")
    p.add_argument("--replicates",type=int,default=10000)
    a=p.parse_args()
    scores=run(a.data,a.output,a.replicates)
    for x in scores:
        if x["setting"]=="common_expanding" and x["target"] in PRIMARY and x["block_years"]==4:
            print(x["station"],x["target"],x["improvement_rmse_days"],x["bootstrap_95_low"],x["bootstrap_95_high"])
