"""Rebuild the 2020 statistical forecasts, extending the old fits to 96/120 h.

Input files live next to this script. Requires Python 3.10+ and NumPy.
"""
import csv
import gzip
import hashlib
import json
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import legacy_methods as model

HERE = Path(__file__).resolve().parent
DATA, RESULTS = HERE / 'data', HERE / 'results'
ISO = '%Y-%m-%dT%H:%MZ'
TYPES = {2:'TD', 3:'TS', 4:'STS', 5:'TY', 6:'EX', 9:'9'}
METHODS = model.METHODS
def csvwrite(path, rows):
    with path.open('w', newline='', encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def load():
    raw=gzip.decompress((DATA/'jma_best_track_1981_2020.txt.gz').read_bytes())
    expected=json.loads((DATA/'local_inputs_provenance.json').read_text())['retained_raw_uncompressed_sha256']
    assert hashlib.sha256(raw).hexdigest()==expected
    with TemporaryDirectory() as tmp:
        f=Path(tmp)/'bst.txt';f.write_bytes(raw);return model.parse(f)

def fit(storms,season=2020,annual_ids=None):
    origins,_=model.encode_origins(storms,end_year=season)
    forecasts=[];meta=[];frozen={}
    for L in model.LEADS:
        rows=[r for r in origins if L in r[-1]]
        years=np.array([r[0].first_year for r in rows])
        init=np.array([r[1] for r in rows],dtype='datetime64[h]')
        valid=init+np.timedelta64(L,'h')
        is_test=(years==season) if annual_ids is None else np.array([r[0].sid in annual_ids for r in rows])
        train=model.training_mask(years,valid,season)&(~is_test); test=np.where(is_test)[0]
        lat,lon=np.array([(r[2].lat,r[2].lon) for r in rows]).T
        obs_lat,obs_lon=np.array([(r[-1][L].lat,r[-1][L].lon) for r in rows]).T
        xy=model.log_xy(lat,lon,obs_lat,obs_lon)
        v={}
        for h,i in ((6,3),(12,4)):
            plat,plon=np.array([(r[i].lat,r[i].lon) for r in rows]).T
            v[h]=-model.log_xy(lat,lon,plat,plon)/h
        day=[r[1].timetuple().tm_yday-1 for r in rows]
        c,b=model.feature_matrix(lat,lon,day,v[6],v[12])
        vm=np.column_stack((v[12],v[6]-v[12]))
        dxy={'stationary':np.zeros((len(test),2)),'motion':v[12][test]*L}
        for method,X in [('clim',c),('learned_motion',vm),('combined',b)]:
            dxy[method]=model.ridge(X[train],xy[train]/L,X[test])*L
            if method=='combined' and L>=24:
                xx=X[train];yy=xy[train]/L
                mu=xx.mean(0);sd=xx.std(0);sd=np.where(sd>1e-12,sd,1.)
                xx=(xx-mu)/sd;ym=yy.mean(0)
                coef=np.linalg.solve(xx.T@xx+len(xx)*.001*np.eye(xx.shape[1]),xx.T@(yy-ym))
                expected=((X[test]-mu)/sd@coef+ym)*L
                np.testing.assert_allclose(expected,dxy[method],atol=1e-8)
                frozen[L]={'feature_center':mu.tolist(),'feature_sd':sd.tolist(),'coef':coef.tolist(),'target_mean_kmh':ym.tolist()}
        coords={m:model.destination(lat[test],lon[test],dxy[m]) for m in METHODS}
        err={m:model.dist(*coords[m],obs_lat[test],obs_lon[test]) for m in METHODS}
        meta.append({'lead_h':L,'train_rows':int(train.sum()),'train_storms':len({r[0].sid for i,r in enumerate(rows) if train[i]}),
                     'last_train_valid_utc':str(max(valid[train]))+'Z','test_rows':len(test)})
        for j,i in enumerate(test):
            st,t,p,_,_,targets=rows[i];target=targets[L]
            record={'storm_id':st.sid,'storm_name':st.name,'issue_utc':t.strftime(ISO),'lead_h':L,
                    'valid_utc':(t+timedelta(hours=L)).strftime(ISO),'initial_best_grade':TYPES[p.grade],
                    'valid_best_grade':TYPES[target.grade],'issue_lat':p.lat,'issue_lon':p.lon,
                    'valid_lat':target.lat,'valid_lon':target.lon}
            for m in METHODS:
                record.update({m+'_lat':round(float(coords[m][0][j]),5),
                               m+'_lon':round(float(coords[m][1][j]),5),
                               m+'_km':round(float(err[m][j]),5)})
            forecasts.append(record)
    return forecasts,meta,frozen

def key(r):
    from datetime import datetime
    t=datetime.fromisoformat(r['issue_utc'].replace('Z','+00:00'))
    return r['storm_id'], t.strftime(ISO), int(r['lead_h'])

def execute():
    RESULTS.mkdir(exist_ok=True)
    storms=load()
    fixes=[{'storm_id':s.sid,'storm_name':s.name,'time_utc':t.strftime(ISO),'best_grade':TYPES.get(p.grade,str(p.grade)),
            'lat':p.lat,'lon':p.lon} for s in storms if s.first_year==2020 for t,p in sorted(s.points.items())]
    csvwrite(RESULTS/'best_track_2020.csv',fixes)
    forecasts, meta, frozen=fit(storms)
    (RESULTS/'combined_coefficients.json').write_text(json.dumps(frozen,indent=2),encoding='utf8')
    csvwrite(RESULTS/'statistical_hindcasts_2020.csv',forecasts)
    csvwrite(RESULTS/'training_cutoffs.csv',meta)
    with (DATA/'previous_2020_errors.csv').open(newline='') as f: old={key(r):r for r in csv.DictReader(f)}
    new={key(r):r for r in forecasts if r['lead_h']<=72}
    assert new.keys()==old.keys(), '2020 hindcast rows changed'
    maximum=max(abs(float(new[k][m+'_km'])-float(old[k][m+'_km'])) for k in old for m in METHODS)
    assert maximum<=0.000011, 'historic errors changed'
    provenance={'reproduced_old_rows':len(old),'old_methods':len(METHODS),'max_abs_error_difference_km':maximum,
                'training_label_cutoff_exclusive_utc':'2020-01-01T00:00Z','new_leads_h':[96,120]}
    (RESULTS/'hindcast_audit.json').write_text(json.dumps(provenance,indent=2),encoding='utf8')
    return provenance
if __name__=='__main__':
    print(execute())
