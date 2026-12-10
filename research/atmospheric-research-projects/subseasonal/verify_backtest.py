"""Expanding-summer probability backtest under the frozen protocol (pure NumPy)."""
import argparse
import csv
from datetime import date,timedelta
from pathlib import Path
import hashlib
import json
import platform

import numpy as np

ROOT=Path(__file__).resolve().parent
D=timedelta(days=1)
MODELS=("climate","season","season_mjo","season_local","season_local_mjo")
SEED=19792007
FROZEN="0cb3f38b57b537a97d13421b68ed0187eafd2cc3733b768b7dfd50e325800292"


def write(path,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load(raw):
    rmm={}; tmin={}
    for p in sorted(raw.glob("rmm_*.csv")):
        with p.open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                day=date.fromisoformat(r["date"]); x,y=float(r["rmm1"]),float(r["rmm2"])
                if day in rmm: raise ValueError(f"Duplicate RMM date {day}")
                if max(abs(x),abs(y))<100 and np.isfinite([x,y]).all(): rmm[day]=(x,y)
    with (raw/"nanjing_daily.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["pair_ok"]=="1" and r["tn_C"]:
                day=date.fromisoformat(r["date"])
                if day in tmin: raise ValueError(f"Duplicate warm-night date {day}")
                tmin[day]=float(r["tn_C"])
    return rmm,tmin


def summer_rows(rmm,tmin,year):
    out=[]; missing=0
    for week in range(10):
        start=date(year,6,22)+D*(7*week)
        use=[start-D*j for j in range(21,14,-1)]
        targets=[start+D*i for i in range(7)]
        if not all(dt in tmin and dt in rmm for dt in use) or not all(dt in tmin for dt in targets):
            missing+=1
            continue
        histories=np.array([rmm[dt] for dt in use])
        target_values=[int(tmin[dt]>=25.) for dt in targets]
        out.append(dict(year=year,week=week+1,target_start=start.isoformat(),target_end=targets[-1].isoformat(),
                        issue=(start-14*D).isoformat(),information_start=use[0].isoformat(),
                        information_end=use[-1].isoformat(),unused_complete_days=(start-use[-1]).days-1,
                        days_relative_july26=(start+3*D-date(year,7,26)).days,
                        recent_warm_fraction=float(np.mean([tmin[dt]>=25. for dt in use])),
                        rmm1_mean=float(histories[:,0].mean()),rmm2_mean=float(histories[:,1].mean()),
                        target_nights=7,warm_nights=sum(target_values),
                        observed_sequence="".join(map(str,target_values))))
    return ([] if missing else out),missing


def design(rows,model,seasonal):
    if model not in MODELS: raise ValueError(model)
    year=np.array([r["year"] for r in rows])
    day=np.array([r["days_relative_july26"] for r in rows],float)
    if seasonal=="quadratic":
        columns=[day,day*day,year]
    elif seasonal=="week_categories":
        w=np.array([r["week"] for r in rows])
        columns=[(w==i).astype(float) for i in range(2,11)]+[year]
    else: raise ValueError(seasonal)
    if "local" in model: columns.append([r["recent_warm_fraction"] for r in rows])
    if "mjo" in model: columns.extend(([r[k] for r in rows] for k in ("rmm1_mean","rmm2_mean")))
    return np.array(columns,dtype=float).T


def prob(z):
    return np.exp(-np.logaddexp(0.,-z))


def fitlog(x,k,n,penalty=.01):
    """Minimize summed binomial negative log likelihood with a fixed ridge."""
    reg=np.eye(x.shape[1])*penalty; reg[0,0]=0.
    beta=np.zeros(x.shape[1])
    objective=lambda b: float(np.sum(n*np.logaddexp(0,x@b)-k*(x@b))+.5*(b@reg@b))
    for _ in range(80):
        p=prob(x@beta)
        g=x.T@(n*p-k)+reg@beta
        H=x.T@((n*p*(1-p))[:,None]*x)+reg
        step=np.linalg.solve(H,g)
        if np.max(abs(step))<3e-10: return beta
        current=objective(beta); rate=1.
        for _ in range(30):
            upd=beta-rate*step
            if objective(upd)<=current+2e-12: break
            rate*=.5
        beta=upd
        if np.max(abs(rate*step))<2e-10: return beta
    raise ArithmeticError("logistic fit failed to converge")


def forecast(train,test,model,seasonal):
    if max(r["year"] for r in train)>=min(r["year"] for r in test):
        raise ValueError("Training includes a test summer")
    if len({r["year"] for r in train})<15: raise ValueError("Require 15 complete prior summers")
    k=np.array([r["warm_nights"] for r in train]); n=np.full(len(k),7.)
    if model=="climate": return np.full(len(test),k.sum()/n.sum())
    A=design(train,model,seasonal); B=design(test,model,seasonal)
    mu=A.mean(0);sd=A.std(0);sd=np.where(sd>1e-12,sd,1.)
    X=np.column_stack((np.ones(len(A)),(A-mu)/sd))
    Z=np.column_stack((np.ones(len(B)),(B-mu)/sd))
    return prob(Z@fitlog(X,k,n))


def brier(k,p):
    k=np.asarray(k);p=np.asarray(p)
    return (k*(1-p)**2+(7-k)*p*p)/7.


def block_idx(n,b,draws):
    rng=np.random.default_rng(SEED+10000*b+n)
    st=rng.integers(0,n,(draws,(n+b-1)//b))
    return ((st[:,:,None]+np.arange(b))%n).reshape(draws,-1)[:,:n]


def calculate(raw,out,draws=20000):
    out.mkdir(exist_ok=True,parents=True)
    protocol_text=(ROOT/"PROTOCOL.md").read_bytes().replace(b"\r\n",b"\n")
    if hashlib.sha256(protocol_text).hexdigest()!=FROZEN: raise ValueError("Protocol checksum changed")
    rmm,tn=load(raw); allrows=[]; years=[]; calendar=[]
    for y in range(1979,2008):
        a,missing=summer_rows(rmm,tn,y)
        calendar.append(dict(year=y,missing_candidate_weeks=missing,included=int(bool(a))))
        if a: allrows+=a; years.append(y)
    if len(years)<=15: raise ValueError("No test years")
    write(out/"eligible_weeks.csv",allrows); write(out/"coverage.csv",calendar)
    preds=[]; metrics=[]; scores=[]; bins=[]; yearscores=[]; influence=[]
    for scope in ("quadratic","week_categories"):
        forecasts=[]
        for y in years[15:]:
            train=[r for r in allrows if r["year"]<y]; test=[r for r in allrows if r["year"]==y]
            q={m:forecast(train,test,m,scope) for m in MODELS}
            for i,r in enumerate(test):
                f=dict(seasonal_basis=scope,train_first=years[0],train_last=max(t["year"] for t in train),
                       train_summers=len(train)//10,**r,**{m:float(q[m][i]) for m in MODELS})
                forecasts.append(f)
        preds.extend(forecasts)
        yy=np.array([r["year"] for r in forecasts])
        kk=np.array([r["warm_nights"] for r in forecasts])
        a={m:np.array([r[m] for r in forecasts]) for m in MODELS}
        bs={m:brier(kk,p) for m,p in a.items()}
        for m,p in a.items():
            pclip=np.clip(p,1e-9,1-1e-9)
            logit=np.log(pclip/(1-pclip));xx=np.column_stack((np.ones(len(p)),logit))
            cal=fitlog(xx,kk,np.full(len(kk),7.),0) if np.ptp(logit)>1e-9 else [float("nan")]*2
            metrics.append(dict(seasonal_basis=scope,model=m,weeks=len(kk),nights=7*len(kk),
                                event_nights=int(kk.sum()),bs=float(bs[m].mean()),
                                bss_vs_climate=1-float(bs[m].mean()/bs["climate"].mean()),
                                mean_probability=float(p.mean()),event_frequency=float(kk.mean()/7),
                                reliability_logit_intercept=cal[0],reliability_logit_slope=cal[1]))
            ids=np.minimum((p*5).astype(int),4)
            for i in range(5):
                subset=ids==i; nn=int(7*subset.sum())
                bins.append(dict(seasonal_basis=scope,model=m,left=i/5,right=(i+1)/5,
                    weeks=int(subset.sum()),nights=nn,warm_nights=int(kk[subset].sum()),
                    mean_probability=float(p[subset].mean()) if nn else "",
                    observed_frequency=float(kk[subset].mean()/7) if nn else ""))
        ann={m:np.array([bs[m][yy==y].mean() for y in years[15:]]) for m in MODELS}
        for j,y in enumerate(years[15:]):
            yearscores.append(dict(seasonal_basis=scope,year=y,event_nights=int(kk[yy==y].sum()),
                **{m:float(val[j]) for m,val in ann.items()},
                primary_bs_improvement=float(ann["season_local"][j]-ann["season_local_mjo"][j])))
        # Scoring a fixed forecast set after removing one held-out summer at a time,
        # not retraining without the summer. Kept separate from preregistered CI.
        for j,y in enumerate(years[15:]):
            x=np.delete(ann["season_local"],j);v=np.delete(ann["season_local_mjo"],j)
            influence.append(dict(seasonal_basis=scope,omitted_score_year=y,bs_improvement=float(x.mean()-v.mean())))
        for ref,candidate in [("season_local","season_local_mjo"),("season","season_mjo"),
                               ("season","season_local"),("climate","season_local_mjo")]:
            refv=ann[ref];cand=ann[candidate]
            for b in [1,2,3]:
                ii=block_idx(len(refv),b,draws)
                r=refv[ii].mean(1);c=cand[ii].mean(1)
                ci=np.quantile(r-c,[.025,.975]);ss=np.quantile(1-c/r,[.025,.975])
                scores.append(dict(seasonal_basis=scope,reference=ref,candidate=candidate,
                    n_test_summers=len(refv),block_years=b,draws=draws,bs_improvement=refv.mean()-cand.mean(),
                    bs_ci_low=ci[0],bs_ci_high=ci[1],bss=1-cand.mean()/refv.mean(),
                    bss_ci_low=ss[0],bss_ci_high=ss[1],wins=int(sum(refv>cand))))
    for fn,arr in [("forecasts",preds),("model_scores",metrics),("comparisons",scores),
                   ("reliability",bins),("by_summer",yearscores),("single_year_influence",influence)]:
        write(out/(fn+".csv"),arr)
    meta=dict(protocol_sha256=FROZEN,immutable_rmm_git_blob="edae07bef848dab0f751c816f4faf1b912e6258b",
              source_hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(raw.glob("*.csv"))},
              numpy=np.__version__,python=platform.python_version(),seed=SEED,draws=draws,
              years_train_initial=years[:15],years_test=years[15:])
    (out/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    return scores


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data",type=Path,default=ROOT/"data")
    p.add_argument("--output",type=Path,default=ROOT/"results");p.add_argument("--draws",type=int,default=20000)
    a=p.parse_args()
    rr=calculate(a.data,a.output,a.draws)
    print([r for r in rr if r["reference"]=="season_local" and r["block_years"]==2])
