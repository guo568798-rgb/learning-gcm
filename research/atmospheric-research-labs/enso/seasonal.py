"""A fixed six-month hindcast contrast for boreal MAM vs SON issue months."""
import csv
from pathlib import Path
import numpy as np
from hindcast import boot_index, export_csv

def seasonal_check(rows,out):
    rows=[r for r in rows if int(r['lead'])==6]
    years=sorted({int(r['origin'][:4]) for r in rows})
    result=[]
    for model in ('persistence','damped','sst','sst_soi'):
        def cube(mos):
            lookup={(r['origin'],):r for r in rows}
            out=[]
            for year in years:
                u=[lookup[(f'{year}-{m:02}',)] for m in mos]
                out.append([[float(z['actual']),float(z[model])] for z in u])
            return np.array(out)
        a,b=cube([3,4,5]),cube([9,10,11])
        def statistics(arr):
            # Input (samples, years, season months, 2). Pool all three months.
            actual=arr[:,:,:,0].reshape(len(arr),-1)
            pred=arr[:,:,:,1].reshape(len(arr),-1)
            ac=actual-actual.mean(axis=1,keepdims=True);pc=pred-pred.mean(axis=1,keepdims=True)
            err=np.sqrt(np.mean((pred-actual)**2,axis=1))
            sd=np.sqrt((ac**2).mean(axis=1))
            cor=(ac*pc).mean(axis=1)/(sd*np.sqrt((pc**2).mean(axis=1)))
            return {'rmse':err,'observed_sd':sd,'rmse_over_sd':err/sd,'correlation':cor}
        draw=boot_index(len(years),3,4000,6113)
        sa,sb=statistics(a[None,:]),statistics(b[None,:])
        ba,bb=statistics(a[draw]),statistics(b[draw])
        for k in sa:
            quant=np.quantile(ba[k]-bb[k],[.025,.975])
            result.append(dict(model=model,lead=6,metric=k,mam_origins=float(sa[k][0]),son_origins=float(sb[k][0]),
                               mam_minus_son=float(sa[k][0]-sb[k][0]),paired_lo=float(quant[0]),paired_hi=float(quant[1]),
                               n_per_season=len(years)*3))
    export_csv(Path(out)/'spring_autumn_contrast.csv',result)
    fixed={'1997-05','2015-05','2023-05'}
    cases=[{k:r[k] for k in ('origin','target','actual','persistence','damped','sst','sst_soi')} for r in rows if r['origin'] in fixed]
    export_csv(Path(out)/'selected_spring_origins.csv',cases)

if __name__=='__main__':
    out=Path(__file__).resolve().parent/'results'
    with (out/'hindcasts.csv').open(encoding='utf-8',newline='') as f:seasonal_check(list(csv.DictReader(f)),out)
