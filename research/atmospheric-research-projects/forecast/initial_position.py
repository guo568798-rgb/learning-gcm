"""Counterfactual hindcasts constrained by published 0 h displacement magnitudes.

Azimuths are unknown. Two expressly assumed scenarios bracket temporal coherence
in direction, without claiming lower/upper skill bounds. One draw applies across
the entire season and across lead times, sharing a displacement per input fix.
"""
import json
from datetime import datetime,timedelta
import numpy as np
import legacy_methods as geom
from verify import DATA,RESULTS,ISO,LEADS,read,unique,csvwrite,pack

DRAWS=1024; SEED=20201231
def forecast(fixes,day,L,model,truth):
    (a,b),(a6,b6),(a12,b12)=fixes
    v6=-geom.log_xy(a,b,a6,b6)/6
    v12=-geom.log_xy(a,b,a12,b12)/12
    _,x=geom.feature_matrix(a,b,np.full_like(a,day),v6,v12)
    mu,sd,c,ym=(np.asarray(model[n]) for n in ('feature_center','feature_sd','coef','target_mean_kmh'))
    xy=((x-mu)/sd@c+ym)*L
    out=geom.destination(a,b,xy)
    return geom.dist(out[0],out[1],*truth)

def run():
    models=json.loads((RESULTS/'combined_coefficients.json').read_text())
    pairs=read(RESULTS/'paired_errors.csv')
    fixes={(r['storm_id'],r['time_utc']):(float(r['lat']),float(r['lon'])) for r in read(RESULTS/'best_track_2020.csv')}
    r0={k[:2]:float(r['jma_error_km']) for k,r in unique(read(DATA/'jma_2020_track_errors.csv')).items() if k[2]==0}
    rng=np.random.default_rng(SEED)
    ids=sorted({k[0] for k in r0}); common={s:rng.uniform(-np.pi,np.pi,DRAWS) for s in ids}
    cache={}
    for k in sorted(r0):
        if k not in fixes:continue
        lat,lon=fixes[k];d=r0[k];theta=rng.uniform(-np.pi,np.pi,DRAWS)
        both={}
        for nd,angle in [('same_bearing_per_storm',common[k[0]]),('independent_bearing_per_fix',theta)]:
            delta=np.stack((d*np.sin(angle),d*np.cos(angle)),axis=-1)
            both[nd]=geom.destination(lat,lon,delta)
        cache[k]=both
    cases=[];res=[]
    for L in LEADS:
        rr=[r for r in pairs if int(r['lead_h'])==L]
        draws={s:[] for s in ['same_bearing_per_storm','independent_bearing_per_fix']}
        base=[];jma=[];storms=set();initial_r=[];past_r=[]
        for r in rr:
            t=datetime.strptime(r['issue_utc'],ISO)
            keys=[(r['storm_id'],(t-timedelta(hours=h)).strftime(ISO)) for h in (0,6,12)]
            if not all(k in cache for k in keys):continue
            truth=(float(r['valid_lat']),float(r['valid_lon']))
            b=float(r['combined_km']);day=t.timetuple().tm_yday-1
            zero=forecast([(np.array([fixes[k][0]]),np.array([fixes[k][1]])) for k in keys],day,L,models[str(L)],truth)
            assert abs(zero[0]-b)<0.00002
            for scenario,arr in draws.items():
                sim=forecast([cache[k][scenario] for k in keys],day,L,models[str(L)],truth)
                arr.append(sim);cases.append(dict(storm_id=r['storm_id'],issue_utc=r['issue_utc'],lead_h=L,scenario=scenario,
                    issue_offset_km=r0[keys[0]],past6_offset_km=r0[keys[1]],past12_offset_km=r0[keys[2]],
                    jma_observed_error_km=int(r['jma_error_km']),combined_best_track_error_km=b,
                    assumed_bearing_mean_error_km=sim.mean(),assumed_bearing_p05_km=np.quantile(sim,.05),
                    assumed_bearing_p95_km=np.quantile(sim,.95)))
            base.append(b);jma.append(int(r['jma_error_km']));storms.add(r['storm_id']);initial_r.append(r0[keys[0]]);past_r+=list(map(r0.get,keys[1:]))
        for scenario,arr in draws.items():
            means=np.mean(arr,axis=0);mu=np.mean(base)
            res.append(dict(lead_h=L,scenario=scenario,all_official_cases=len(rr),cases_with_three_known_offsets=len(arr),storms=len(storms),
                mean_issue_offset_km=np.mean(initial_r),mean_of_past6_and_past12_offsets_km=np.mean(past_r),
                jma_observed_mean_km=np.mean(jma),combined_best_track_mean_km=mu,
                simulated_mean_km=means.mean(),simulated_minus_best_track_mean_km=means.mean()-mu,
                simulated_season_mean_p05_km=np.quantile(means,.05),simulated_season_mean_p95_km=np.quantile(means,.95),
                mean_fraction_of_cases_beating_jma=np.mean(np.asarray(arr)<np.asarray(jma)[:,None])))
    csvwrite(RESULTS/'initial_position_scenarios.csv',pack(res))
    csvwrite(RESULTS/'initial_position_cases.csv',pack(cases))
    return pack(res)
if __name__=='__main__':
    for r in run():print(r['lead_h'],r['scenario'],r['cases_with_three_known_offsets'],r['simulated_minus_best_track_mean_km'])
