"""Pair by JMA cyclone identifier, UTC issuance and forecast lead.

JMA errors are published integers. No operational forecast coordinates are inferred.
"""
import csv
from collections import Counter, defaultdict
from datetime import datetime,timedelta
import json
import numpy as np
from fit_baselines import DATA, RESULTS, ISO, METHODS, key, csvwrite

LEADS=(24,48,72,96,120)
GRADES={'TS','STS','TY'}
SEED=20200901
REPEATS=10000
def read(p):
    with p.open(newline='',encoding='utf8') as f: return list(csv.DictReader(f))
def unique(rows):
    out={key(r):r for r in rows}
    if len(out)!=len(rows): raise ValueError('duplicate storm/issue/lead')
    return out
def q(a,p):return float(np.quantile(a,p))
def clean(r):
    return {k:(round(float(v),5) if isinstance(v,(float,np.floating)) else v) for k,v in r.items()}
def pack(rows):
    return [clean(r) for r in rows]
def aligned_stat(rows,L,sample):
    out=[];storms=np.array([r['storm_id'] for r in rows])
    ids,ind=np.unique(storms,return_inverse=True)
    counts=np.bincount(ind)
    rng=np.random.default_rng(SEED+L)
    blocks=rng.integers(0,len(ids),size=(REPEATS,len(ids)))
    j=np.array([r['jma_error_km'] for r in rows])
    for m in METHODS:
        stat=np.array([r[m+'_km'] for r in rows]);diff=stat-j
        moments=np.bincount(ind,weights=diff);sums=np.bincount(ind,weights=stat)
        draws=moments[blocks].sum(axis=1)/counts[blocks].sum(axis=1)
        ratio_draws=100*moments[blocks].sum(axis=1)/sums[blocks].sum(axis=1)
        loo=(diff.sum()-moments)/(len(rows)-counts) if len(ids)>1 else np.array([np.nan])
        out.append(dict(sample=sample,lead_h=L,method=m,n=len(j),storms=len(ids),
            jma_mean_km=j.mean(),baseline_mean_km=stat.mean(),
            jma_median_km=q(j,.5),baseline_median_km=q(stat,.5),
            jma_p90_km=q(j,.90),baseline_p90_km=q(stat,.90),
            baseline_minus_jma_mean_km=diff.mean(),
            jma_reduction_relative_to_baseline_pct=100*diff.mean()/stat.mean(),
            jma_smaller_errors=int((diff>0).sum()),ties=int((diff==0).sum()),baseline_smaller_errors=int((diff<0).sum()),
            mean_gain_storm_boot95_lo_km=q(draws,.025),mean_gain_storm_boot95_hi_km=q(draws,.975),
            reduction_storm_boot95_lo_pct=q(ratio_draws,.025),reduction_storm_boot95_hi_pct=q(ratio_draws,.975),
            gain_equal_storm_weight_km=(moments/counts).mean(),
            gain_after_drop_one_storm_min_km=loo.min(),gain_after_drop_one_storm_max_km=loo.max(),
            storms_with_positive_mean_gain=int((moments>0).sum())))
    return out

def execute():
    RESULTS.mkdir(exist_ok=True)
    op=unique(read(DATA/'jma_2020_track_errors.csv'))
    stat=unique(read(RESULTS/'statistical_hindcasts_2020.csv'))
    expected=read(DATA/'jma_table4_1.csv')
    fixes={(r['storm_id'],r['time_utc']):r for r in read(RESULTS/'best_track_2020.csv')}
    # Complete independent transcription of the Maysak Appendix 3 panel, including blanks.
    independent={}
    for r in read(DATA/'maysak_independent_read.csv'):
        for L in (0,)+LEADS:
            if r['h'+str(L)]!='':
                independent['2009',r['issue_utc'],L]=(int(r['h'+str(L)]),r['initial_best_grade'],r['initial_oper_grade'])
    found={k:(int(r['jma_error_km']),r['initial_best_grade'],r['initial_oper_grade']) for k,r in op.items() if k[0]=='2009'}
    assert found==independent,'independent Maysak transcription mismatch'
    allpairs={};audit=[];excluded=[];grade_disagreements=[]
    for k in sorted(op.keys()|stat.keys()):
        s,t,L=k;valid=(datetime.strptime(t,ISO)+timedelta(hours=L)).strftime(ISO)
        initgrade=fixes.get((s,t),{}).get('best_grade','')
        vgrade=fixes.get((s,valid),{}).get('best_grade','')
        opr=op.get(k); sr=stat.get(k)
        pubgrade=opr['initial_best_grade'] if opr else ''
        if opr and initgrade and pubgrade!=initgrade:
            grade_disagreements.append(dict(storm_id=s,issue_utc=t,lead_h=L,appendix_best_grade=pubgrade,archive_best_grade=initgrade))
        strict=(initgrade in GRADES and vgrade in GRADES)
        official=bool(opr and L in LEADS and pubgrade in GRADES and vgrade in GRADES)
        if not opr:reason='no_12h_column' if L==12 else 'no_published_error_at_this_key'
        elif not L:reason='initial_position_only'
        elif pubgrade not in GRADES:reason='initial_best_grade_outside_JMA_rule'
        elif vgrade not in GRADES:reason='valid_best_grade_outside_JMA_rule'
        elif not sr:reason='no_stat_model_at_this_key'
        else:reason='paired'
        aud={'storm_id':s,'issue_utc':t,'lead_h':L,'valid_utc':valid,'initial_best_grade':initgrade,
             'appendix_initial_best_grade':pubgrade,'valid_best_grade':vgrade,'jma_error_present':int(opr is not None),'jma_official_scored':int(official),
             'stat_present':int(sr is not None),'stat_meets_JMA_endpoint_rule':int(bool(sr and strict)),'status':reason}
        audit.append(aud)
        if reason!='paired':excluded.append(aud);continue
        assert sr['initial_best_grade']==initgrade and sr['valid_best_grade']==vgrade
        pair=dict(storm_id=s,storm_name=sr['storm_name'],issue_utc=t,lead_h=L,valid_utc=valid,
            initial_best_grade=initgrade,initial_oper_grade=opr['initial_oper_grade'],valid_best_grade=vgrade,
            issue_lat=float(sr['issue_lat']),issue_lon=float(sr['issue_lon']),
            valid_lat=float(sr['valid_lat']),valid_lon=float(sr['valid_lon']),
            pdf_page=int(opr['pdf_page']),jma_error_km=int(opr['jma_error_km']))
        pair.update({m+'_km':float(sr[m+'_km']) for m in METHODS})
        pair['combined_minus_jma_km']=round(pair['combined_km']-pair['jma_error_km'],5)
        allpairs[k]=pair
    pairs=list(allpairs.values())
    allorigins=set.intersection(*[{k[:2] for k in allpairs if k[2]==L} for L in LEADS])
    checks=[];summ=[];by=[];flow=[]
    for r in expected:
        L=int(r['lead_h']);s=r['storm_id']
        keys=[k for k,v in op.items() if k[2]==L and (k[0]==s or s=='ALL') and
            v['initial_best_grade'] in GRADES and
            fixes.get((k[0],(datetime.strptime(k[1],ISO)+timedelta(hours=L)).strftime(ISO)),{}).get('best_grade') in GRADES]
        e=[int(op[k]['jma_error_km']) for k in keys]
        n=int(r['published_n']);mu=float(r['published_mean_km']) if n else None
        d=abs(float(np.mean(e))-mu) if n and e else None
        sd=float(r['published_sd_km']) if n else None
        ds=abs(float(np.std(e))-sd) if n and e else None
        # Both published case errors and aggregate means are independently rounded to km.
        checks.append(dict(storm_id=s,storm_name=r['storm_name'],lead_h=L,published_n=n,recovered_n=len(e),
            published_mean_km=mu if n else '',recovered_mean_km=np.mean(e) if e else '',
            abs_mean_discrepancy_km=d if d is not None else '',published_sd_km=sd if n else '',
            recovered_population_sd_km=np.std(e) if e else '',abs_sd_discrepancy_km=ds if ds is not None else '',
            count_matches=int(n==len(e)),mean_within_rounding_bound=int(n==len(e) and (not n or d<=1.000001))))
    assert all(r['count_matches'] and r['mean_within_rounding_bound'] for r in checks)
    for L in (12,)+LEADS:
        rows=[p for p in pairs if p['lead_h']==L]
        horizon=[a for a in audit if a['lead_h']==L]
        flow.append({'lead_h':L,'jma_nonblank':sum(a['jma_error_present'] for a in horizon),
            'jma_official_scored':sum(a['jma_official_scored'] for a in horizon),'stat_rows':sum(a['stat_present'] for a in horizon),
            'stat_rows_two_TS_endpoints':sum(a['stat_meets_JMA_endpoint_rule'] for a in horizon),'paired_rows':len(rows),
            'paired_storms':len(set(r['storm_id'] for r in rows)),
            'common_5_lead_origins':sum((r['storm_id'],r['issue_utc']) in allorigins for r in rows)})
        if L==12:continue
        summ.extend(aligned_stat(rows,L,'each_lead'))
        shared=[r for r in rows if (r['storm_id'],r['issue_utc']) in allorigins]
        summ.extend(aligned_stat(shared,L,'same_origins_all_five_leads'))
        for sid in sorted(set(p['storm_id'] for p in rows)):
            g=[p for p in rows if p['storm_id']==sid]
            for method in METHODS:
                e=np.array([p['jma_error_km'] for p in g]);m=np.array([p[method+'_km'] for p in g])
                by.append({'storm_id':sid,'storm_name':g[0]['storm_name'],'lead_h':L,'method':method,'n':len(g),
                           'jma_mean_km':e.mean(),'baseline_mean_km':m.mean(),'baseline_minus_jma_km':(m-e).mean(),
                           'jma_reduction_relative_to_baseline_pct':100*(m-e).mean()/m.mean(),'jma_smaller_errors':int((e<m).sum())})
    csvwrite(RESULTS/'paired_errors.csv',pack(pairs))
    csvwrite(RESULTS/'case_status.csv',audit)
    csvwrite(RESULTS/'coverage.csv',flow)
    csvwrite(RESULTS/'paired_summary.csv',pack(summ))
    csvwrite(RESULTS/'by_storm.csv',pack(by))
    csvwrite(RESULTS/'table4_1_check.csv',pack(checks))
    summary={'number_of_paired_cases':len(pairs),'all_five_lead_common_origins':len(allorigins),
       'bootstrap_unit':'entire cyclone, stratified by lead; ratio of resampled sums; percentile interval',
       'bootstrap_repeats':REPEATS,'bootstrap_seed_base':SEED,'max_abs_mean_discrepancy_km':max(float(r['abs_mean_discrepancy_km'] or 0.) for r in checks),
       'max_abs_sd_discrepancy_km':max(float(r['abs_sd_discrepancy_km'] or 0.) for r in checks),
       'maysak_independent_nonblank_cells_checked':len(independent),
       'official_storm_lead_and_season_checks':len(checks),'official_failures':0,'initial_grade_source_disagreements':grade_disagreements,
       'all_key_dispositions':dict(Counter(r['status'] for r in audit))}
    (RESULTS/'verification.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    return summary
if __name__=='__main__':print(execute())
