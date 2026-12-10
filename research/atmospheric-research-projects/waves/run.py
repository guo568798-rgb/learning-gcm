"""Run the offline OLR experiments and regenerate the tables and figures."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from figures import hov_plot, spectrum_plot
from spectra import BANDS, annual_sign_test, axes, band_masks, describe, parity, per_window, seasonal_residual, smooth_background, surrogates, temporal

ROOT=Path(__file__).resolve().parent
def load_data(path):
    with np.load(path,allow_pickle=False) as ds:
        raw=(ds["quarter_wm2"].astype(np.float32)/4 if "quarter_wm2" in ds else ds["olr_wm2"])
        lat,lon,dates=ds["lat"],ds["lon"],ds["date"]
    meta=json.loads(path.with_name("provenance.json").read_text(encoding="utf-8"))
    if hashlib.sha256(raw.astype("<f4").tobytes()).hexdigest()!=meta["canonical_olr_sha256"]:raise ValueError("Observation payload hash failed")
    if not (raw.shape==(1827,13,144) and np.all(np.diff(dates).astype(int)==1) and np.allclose(np.diff(lon),2.5) and np.allclose(lat,-lat[::-1])):raise ValueError("Invalid grid")
    return raw,lat,lon,dates
def save_csv(path,rows):
    with path.open("w",encoding="utf-8",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def regular(x,lat,w,step):
    starts=np.arange(0,len(x)-w+1,step)
    s,a,wt=parity(x,lat)
    z=temporal(s,w,starts)
    p=per_window(z,wt).mean(0); q=per_window(temporal(a,w,starts),wt).mean(0)
    return starts,z,p,q,wt
def run(input_path,out,draws=63):
    raw,lat,lon,dates=load_data(input_path)
    out.mkdir(exist_ok=True,parents=True)
    anom=seasonal_residual(raw)
    base={}; cases=[]; annual=[]; controls=[]; robust=[]
    for w,bound,step,remove in [(128,15,64,True),(96,15,48,True),(160,15,80,True),(128,10,64,True),(128,15,128,True),(128,15,64,False)]:
        keep=np.abs(lat)<=bound
        inp=anom if remove else raw
        starts,z,p,q,wt=regular(inp[:,keep],lat[keep],w,step)
        f,k=axes(w,len(lon)); masks=band_masks(f,k); basecase=(w,bound,step,remove)==(128,15,64,True)
        for par,ps in (("S",p),("A",q)):
            for b,d in describe(ps,masks,f,k).items():
                cases.append(dict(window=w,step=step,latitude_bound=bound,annual_harmonics=3 if remove else 0,
                                  n_windows=len(starts),parity=par,band=b,**d))
        if basecase:
            base["symmetric"]=describe(p,masks,f,k); base["antisymmetric"]=describe(q,masks,f,k)
            bg=smooth_background(p,q)
            spectrum_plot(out/"spectrum.svg",p,q,bg,f,k)
            # Local smooth-background ratio is descriptive only. Report ratios of summed powers.
            for it in (4,8,16):
                bkg=smooth_background(p,q,it)
                for band,(east,_) in masks.items():robust.append(dict(passes=it,band=band,signal_to_background=float(p[east].sum()/bkg[east].sum())))
            np.savez_compressed(out/"spectrum.npz",freq_cpd=f,k=k,symmetric=p,antisymmetric=q,background=bg)
            null=surrogates(z,wt,f,k,n_draws=draws)
            for b,rs in null.items():
                for i,r in enumerate(rs):controls.append(dict(draw=i+1,band=b,ratio=r))
                observed=base["symmetric"][b]["ratio"]
                base["symmetric"][b].update(null_q025=float(np.quantile(rs,.025)),null_median=float(np.median(rs)),
                    null_q975=float(np.quantile(rs,.975)),null_p=float((1+(rs>=observed).sum())/(1+len(rs))))
        del z,p,q
    # Full 128-day windows contained in each calendar year, 64-day hop. These avoid leakage at year boundaries.
    for yr in list(range(2000,2005)):
        keep=dates.astype("datetime64[Y]")==np.datetime64(str(yr),"Y")
        s,a,wt=parity(anom[keep],lat); starts=np.arange(0,len(s)-128+1,64);f,k=axes(128,len(lon))
        p=per_window(temporal(s,128,starts),wt).mean(0)
        for b,d in describe(p,band_masks(f,k),f,k).items():annual.append(dict(year=yr,windows=len(starts),band=b,**d))
    for b in BANDS:
        v=np.array([[r["east"],r["west"]] for r in annual if r["band"]==b])
        ratios=[(v.sum(0)-row)[0]/(v.sum(0)-row)[1] for row in v]
        base["symmetric"][b].update(year_block_sign_p=annual_sign_test(v),
                                     annual_ratio_min=float(np.min(v[:,0]/v[:,1])),annual_ratio_max=float(np.max(v[:,0]/v[:,1])),
                                     leave_one_year_min=float(min(ratios)),leave_one_year_max=float(max(ratios)))
    hov_plot(out/"hovmoller.svg",dates,lon,np.average(anom,axis=1,weights=np.cos(np.deg2rad(lat))),band_masks)
    save_csv(out/"sensitivity.csv",cases);save_csv(out/"annual.csv",annual);save_csv(out/"longitude_null.csv",controls);save_csv(out/"background.csv",robust)
    (out/"summary.json").write_text(json.dumps(base,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(base["symmetric"],indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=ROOT/"data"/"olr.npz");p.add_argument("--out",type=Path,default=ROOT/"outputs")
    p.add_argument("--draws",type=int,default=63)
    args=p.parse_args()
    if args.draws<1:p.error("--draws must be positive")
    run(args.input,args.out,args.draws)
