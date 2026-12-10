"""Independent reanalysis from frozen inputs. Never imports or writes the three studies."""
from pathlib import Path
from datetime import date,timedelta
import calendar,csv,json,math
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent;PROJECT=HERE.parent.parent;RES={}

def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def same(a,b,tol=1e-8):
    if not np.allclose(a,b,rtol=0,atol=tol):raise AssertionError((a,b))
def txt_rows(path):
    return [l.split() for l in path.read_text(encoding="utf-8").splitlines() if l.strip() and not l.lstrip().startswith("#")]

def volcano():
    root=PROJECT/"volcano";d=root/"data";hold=12*1991+5
    def annual(name,scale):
        return {12*int(s[0])+i:float(z)*scale for s in txt_rows(d/name) for i,z in enumerate(s[1:13])}
    T=annual("GISTEMP.txt",.01);en=annual("NINO34.txt",1)
    ao={math.floor(float(s[0])*12+1e-7):float(s[1]) for s in txt_rows(d/"AOD.txt")}
    ts=sorted(T)
    assert len(ts)==744 and set(ao)==set(en)==set(T)
    pre=range(hold-24,hold);post=range(hold+6,hold+18)
    avg=lambda vals,indices:np.mean([vals[i] for i in indices])
    diff=lambda vals:float(avg(vals,post)-avg(vals,pre))
    # Alternative design matrix: twelve month intercepts (no global intercept).
    def design(i):
        return [float(i%12==m) for m in range(12)]+[(i-hold)/120,en[i-3]]
    train=[i for i in ts if 1955<=i//12<=2010 and not (hold-24<=i<=hold+36) and max(ao[j] for j in range(i-12,i+1))<.025]
    b=np.linalg.lstsq([design(k) for k in train],[T[k] for k in train],rcond=None)[0]
    residual={i:T[i]-np.dot(b,design(i)) for i in ts[3:]}
    peak=max(range(hold,hold+25),key=lambda i:ao[i])
    trough=min(range(hold+2,hold+23),key=lambda i:avg(residual,range(i-2,i+3)))
    placebo=[y for y in range(1957,2009) if abs(12*y+5-hold)>48 and max(ao[j] for j in range(12*y+5-24,12*y+5+25))<.025]
    ref=json.loads((root/"results/summary.json").read_text())
    for val,key in [(len(train),"n_training_months"),(diff(T),"raw_contrast_degC"),(diff(residual),"residual_contrast_degC"),
        (ao[peak],"aod_peak"),(peak-hold,"aod_peak_lag"),(trough-hold,"residual_trough_center_lag"),(len(placebo),"placebo_count")]:same(val,ref[key])
    sat={}
    for name in ("RSS_TLT","RSS_TLS"):
        records=txt_rows(d/(name+".txt"))
        sat[name]={int(s[0])*12+int(s[1])-1:float(s[3]) for s in records if s[0].isdigit()}
    satdiff={k:diff(v) for k,v in sat.items()}
    for q in read_csv(root/"results/satellite_layer_comparison.csv"):
        if q["series"] in ("TLT_20S_20N","TLS_20S_20N"):same(satdiff["RSS_"+q["series"][:3]],float(q["raw_change_degC"]),1e-6)
    same(ao[1992*12+1],.1494)
    return dict(months=len(ts),fit_months=len(train),baseline_months=len(pre),post_months=len(post),raw_post_minus_pre=diff(T),
        residual_post_minus_pre=diff(residual),peak_aod=ao[peak],peak_months_after_eruption=peak-hold,
        residual_five_month_low_center_lag=trough-hold,quiet_junes=len(placebo),rss_tropical_raw=satdiff)

def qbo():
    root=PROJECT/"qbo"; lines=sum([f.read_text(encoding="ascii").splitlines() for f in sorted((root/"data").glob("qbo_*.dat"))],[])
    names=(70,50,40,30,20,15,10);u=[];dates=[]
    for i,l in enumerate(lines):
        y=1976+i//12;m=i%12+1;assert l[6:10]==f"{y%100:02d}{m:02d}"
        # Split 7-character records; optional trailing character is a report-count flag.
        fields=[l.ljust(60)[11+7*j:18+7*j] for j in range(7)]
        u.append([float(f[:5])*.1 for f in fields]);dates.append(f"{y}-{m:02d}")
    u=np.asarray(u);assert u.shape==(600,7)
    y=u[:,names.index(50)];upper=u[:,names.index(30)]
    cmp=read_csv(root/"results/forecasts.csv");ref={(int(r["lead"]),r["target"]):r for r in cmp}
    out={}
    for h in (3,6):
        truth=y[288:];results=[]
        for big in (False,True):
            def x(t):
                phase=2*np.pi*((t+h)%12)/12
                ll=[np.sin(phase),np.cos(phase)]+[y[t-n] for n in (0,1,2,3,6,9,12,18,24)]
                if big:ll.extend(upper[t-n] for n in (0,3,6))
                return ll
            allx=np.array([x(i) for i in range(24,600-h)])
            pred=[]
            for target in range(288,600):
                issue=target-h;train_end=issue-h
                A=allx[:train_end-24+1];o=allx[issue-24]
                obs=y[24+h:issue+1];assert len(obs)==len(A)
                mu,sd=A.mean(0),A.std(0);Z=(A-mu)/sd
                # Augmented least squares solves ridge without using the study's normal equations.
                b=np.linalg.lstsq(np.vstack([Z,np.eye(Z.shape[1])]),np.r_[obs-obs.mean(),np.zeros(Z.shape[1])],rcond=None)[0]
                v=obs.mean()+np.dot((o-mu)/sd,b);pred.append(v)
                r=ref[h,dates[target]];assert r["origin"]==r["last_training_target"]==dates[issue]
                same(v,float(r["lower_plus_upper" if big else "lower_ar"]),2e-7);same(y[target],float(r["observed50_ms"]))
            results.append(np.asarray(pred))
        def rms(x):return float(np.sqrt(np.mean((x-truth)**2)))
        out[str(h)]={"origins":len(truth),"persistence":rms(y[288-h:600-h]),"lower_only":rms(results[0]),
                     "plus_upper":rms(results[1]),"improvement":rms(results[0])-rms(results[1])}
        # Draw 28 consecutive circular months in paired blocks; avoid a 40000 x 312 index matrix.
        errors=np.stack([(v-truth)**2 for v in results])
        rng=np.random.default_rng(912107+h);samples=[];n=len(truth)
        for _ in range(40):
            start=rng.integers(0,n,(1000,math.ceil(n/28)))
            draws=((start[:,:,None]+np.arange(28))%n).reshape(1000,-1)[:,:n]
            re=np.sqrt(errors[:,draws].mean(axis=2))
            samples.extend(re[0]-re[1])
        ci=np.quantile(samples,[.025,.975])
        original=next(r for r in read_csv(root/"results/prediction_uncertainty.csv") if int(r["lead"])==h and r["sample"]=="all_test_months_28month_blocks")
        same(ci,[float(original["ci_low"]),float(original["ci_high"])],.08)
        out[str(h)]["independent_28month_block_95pct_ms"]=list(ci)
    def onsets(series):
        prev=None;cc={-1:[],1:[]}
        for i in range(len(series)-2):
            sub=series[i:i+3]
            phase=1 if min(sub)>=2 else -1 if max(sub)<=-2 else 0
            if phase and phase!=prev:
                if prev is not None:cc[phase].append(i)
                prev=phase
        return cc
    ev=onsets(upper);le=onsets(y);cycles=[(a,b) for a,b in zip(ev[1],ev[1][1:]) if a>=288]
    def ordered_match(A,B):
        # Shortest path over two event lists. An unpaired event costs 1000;
        # no change in absolute lag can outweigh a lost matched pair here.
        cost=np.zeros((len(A)+1,len(B)+1),int);step=np.zeros_like(cost)
        cost[:,0]=1000*np.arange(len(A)+1);cost[0,:]=1000*np.arange(len(B)+1)
        for i,a in enumerate(A,1):
            for j,b in enumerate(B,1):
                q=(cost[i-1,j-1]+abs(a-b) if abs(a-b)<=15 else 10**8,
                   cost[i-1,j]+1000,cost[i,j-1]+1000)
                k=int(np.argmin(q));cost[i,j]=q[k];step[i,j]=k
        i,j=len(A),len(B);res={}
        while i and j:
            k=step[i,j]
            if k==0:res[A[i-1]]=B[j-1]-A[i-1];i-=1;j-=1
            elif k==1:i-=1
            else:j-=1
        return res
    matched={k:ordered_match(ev[k],le[k]) for k in (1,-1)}
    lag={str(k):{"n":len(mm),"mean_months":float(np.mean(list(mm.values())))} for k,mm in matched.items()}
    paired=[]
    for i,j in zip(ev[1],ev[1][1:]):
        east=[v for v in ev[-1] if i<v<j]
        if len(east)==1 and i in matched[1] and east[0] in matched[-1]:
            paired.append(matched[-1][east[0]]-matched[1][i])
    within=np.asarray(paired);rng=np.random.default_rng(542103)
    bci=np.quantile(rng.choice(within,(40000,len(within)),replace=True).mean(axis=1),[.025,.975])
    rq=read_csv(root/"results/within_cycle_summary.csv")[0]
    same(np.mean(within),float(rq["mean_easterly_minus_westerly_lag_months"]));same(len(within),int(rq["n_cycles"]))
    same(bci,[float(rq["ci_low"]),float(rq["ci_high"])],.23)
    refc=read_csv(root/"results/prediction_uncertainty.csv")
    for r in refc:
        if r["cycles"]:same(len(cycles),int(r["cycles"]));same(sum(b-a for a,b in cycles),int(r["months"]))
    return dict(months=len(u),levels=len(names),segment_id_counts=dict(Counter(l[:5] for l in lines)),
        lead_months=out,complete_cycle_blocks=len(cycles),complete_cycle_months=sum(b-a for a,b in cycles),
        west_periods_30hpa=len(ev[1])-1,west_median_months=float(np.median(np.diff(ev[1]))),
        phase_lag_30_to_50=lag,paired_phase_cycles=len(within),paired_easterly_extra_months=float(np.mean(within)),
        paired_cycles_where_easterly_slower=int(sum(within>0)),paired_equal=int(sum(within==0)),
        independently_resampled_95pct_extra_months=list(bci))

def logistic(A,y,B):
    # Independent, ungrouped Bernoulli likelihood iteration via weighted least squares.
    mu,sd=A.mean(0),A.std(0);X=np.c_[np.ones(len(A)),(A-mu)/sd];Z=np.c_[np.ones(len(B)),(B-mu)/sd]
    beta=np.zeros(X.shape[1]);reg=np.diag([0.]+[.1]*(X.shape[1]-1))
    for _ in range(50):
        eta=X@beta;pr=1/(1+np.exp(-eta));w=pr*(1-pr)
        ww=np.sqrt(w);working=eta+(y-pr)/w
        new=np.linalg.lstsq(np.vstack([ww[:,None]*X,reg]),np.r_[ww*working,np.zeros(len(beta))],rcond=None)[0]
        change=np.max(np.abs(beta-new));beta=new
        if change<1e-10:break
    return 1/(1+np.exp(-Z@beta))

def subseasonal():
    root=PROJECT/"subseasonal";D=timedelta(days=1)
    rmm={date.fromisoformat(r["date"]):[float(r["rmm1"]),float(r["rmm2"])] for f in (root/"data").glob("rmm_*.csv") for r in read_csv(f)}
    temp={date.fromisoformat(r["date"]):float(r["tn_C"]) for r in read_csv(root/"data/nanjing_daily.csv") if r["pair_ok"]=="1"}
    raw=(PROJECT/"nanjing/data/nanjing_jja_1951_2025.dly").read_text(encoding="ascii").splitlines()
    matched=0
    for l in raw:
        yr,mo=int(l[11:15]),int(l[15:17])
        if 1979<=yr<=2007 and l[17:21]=="TMIN":
            for i in range(calendar.monthrange(yr,mo)[1]):
                cell=l[21+8*i:29+8*i];assert cell[6]==" " and int(cell[:5])!=-9999
                same(int(cell[:5])/10,temp[date(yr,mo,i+1)]);matched+=1
    assert len(rmm)==len(temp)==matched==2668
    same(rmm[date(1994,6,1)],[-.94558001,-.000498201989])
    allweeks=read_csv(root/"results/eligible_weeks.csv")
    byday={r["target_start"]:r for r in allweeks}
    actual=[];stuff=[];weeks=[];years=[]
    for yr in range(1979,2008):
        for j in range(10):
            t=date(yr,6,22)+7*j*D;prior=[t-k*D for k in range(21,14,-1)];later=[t+k*D for k in range(7)]
            label=(t+3*D-date(yr,7,26)).days;local=np.mean([temp[d]>=25 for d in prior])
            mjo=np.mean([rmm[d] for d in prior],axis=0)
            hit=[int(temp[d]>=25) for d in later];r=byday[t.isoformat()]
            assert r["information_end"]==prior[-1].isoformat() and r["issue"]==(t-14*D).isoformat()
            assert r["observed_sequence"]=="".join(map(str,hit)) and (t-prior[-1]).days-1==14
            same([local,*mjo],[float(r[k]) for k in ("recent_warm_fraction","rmm1_mean","rmm2_mean")])
            actual.append(hit);stuff.append([label,label**2,yr,local,*mjo]);years.append(yr);weeks.append(t.isoformat())
    X,Y,years=np.array(stuff),np.array(actual),np.array(years)
    stored={r["target_start"]:r for r in read_csv(root/"results/forecasts.csv") if r["seasonal_basis"]=="quadratic"}
    probs=[[],[]]
    for yr in range(1994,2008):
        train=years<yr;test=years==yr
        for j,cols in enumerate((4,6)):
            prob=logistic(np.repeat(X[train,:cols],7,axis=0),Y[train].ravel(),X[test,:cols])
            for i,pred in zip(np.nonzero(test)[0],prob):
                r=stored[weeks[i]]
                assert int(r["train_last"])==yr-1 and int(r["train_summers"])==yr-1979
                same(float(r["season_local" if j==0 else "season_local_mjo"]),pred,1e-7)
            probs[j].extend(prob)
    obs=Y[years>=1994];loss=np.array([((np.array(pr)[:,None]-obs)**2).mean(axis=1) for pr in probs])
    bs=loss.mean(1);season=loss.reshape(2,14,10).mean(2);gain=season[0]-season[1]
    # Independent seed and 50k resamples, same joint two-summer circular-block estimand.
    rng=np.random.default_rng(34289);starts=rng.integers(0,14,(50000,7))
    ids=np.stack([starts,(starts+1)%14],axis=-1).reshape(-1,14)
    means=season[:,ids].mean(2);ci=np.quantile(1-means[1]/means[0],[.025,.975])
    ref=next(r for r in read_csv(root/"results/comparisons.csv") if r["seasonal_basis"]=="quadratic" and
        r["block_years"]=="2" and r["reference"]=="season_local" and r["candidate"]=="season_local_mjo")
    same(float(ref["bss"]),1-bs[1]/bs[0],1e-8)
    same(ci,[float(ref["bss_ci_low"]),float(ref["bss_ci_high"])],.0015)
    return dict(input_days=len(temp),eligible_weeks=len(Y),test_weeks=len(obs),test_nights=obs.size,events=int(obs.sum()),
       wins=int(sum(gain>0)),Brier_local=float(bs[0]),Brier_plus_MJO=float(bs[1]),BSS=float(1-bs[1]/bs[0]),
       independently_resampled_95pct_BSS=[float(q) for q in ci],seed=34289,bootstrap_draws=50000)

if __name__=="__main__":
    result={k:f() for k,f in (("volcano",volcano),("qbo",qbo),("subseasonal",subseasonal))}
    (HERE/"checks.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))
