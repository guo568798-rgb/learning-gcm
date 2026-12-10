"""External-year forecast comparison and partial identification from aggregate tables."""
import csv,gzip,hashlib,json,sys
from collections import defaultdict
from datetime import datetime,timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent
sys.path.insert(0,str(BASE))
import legacy_methods as model
from fit_baselines import load,fit,ISO, csvwrite,key
from verify import GRADES, read, aligned_stat, LEADS, pack, unique
DATA=ROOT/'data';OUT=ROOT/'results'

def prepare():
    hist=load()
    raw=gzip.decompress((DATA/'best_track_extra_2021_2022.txt.gz').read_bytes())
    assert hashlib.sha256(raw).hexdigest()==json.loads((DATA/'extra_track_sha256.json').read_text())['uncompressed']
    with TemporaryDirectory() as tmp:
        f=Path(tmp)/'extra.txt';f.write_bytes(raw);return hist+model.parse(f)

def official_table(y):
    return read({2019:DATA/'jma_2019_aggregate.csv',2020:BASE/'data/jma_table4_1.csv',
            2021:DATA/'jma_2021_table4_1.csv',2022:DATA/'jma_2022_aggregate.csv'}[y])

def bounds(values,reported_n):
    if not 0<reported_n<=len(values):raise ValueError('infeasible reported count')
    ss=np.sort(values)
    return float(np.mean(ss[:reported_n])),float(np.mean(ss[-reported_n:]))

def main():
    OUT.mkdir(exist_ok=True);storms=prepare();allbounds=[];annualbounds=[];paired_all=[];summary_all=[];yearcheck=[];training=[];drops=[];candidates=[];maxsupport=[]
    aere={key(r):float(r['jma_error_km']) for r in read(DATA/'aere_2022_missing_initial.csv')}
    spot2019={key(r):float(r['jma_error_km']) for r in read(DATA/'2019_spot_checks.csv')}
    for year in (2019,2020,2021,2022):
        tab=official_table(year)
        ids={r['storm_id'] for r in tab if r['storm_id']!='ALL'}
        tracks={s.sid:s for s in storms if s.sid in ids}
        assert set(tracks)==ids
        if year==2020:
            predictions=read(BASE/'results/statistical_hindcasts_2020.csv')
            cutoffs=read(BASE/'results/training_cutoffs.csv')
        else:
            predictions,cutoffs,_=fit(storms,year,ids)
        for c in cutoffs:training.append({'year':year,**c})
        stats=unique(predictions)
        leads=sorted({int(r['lead_h']) for r in tab})
        universe=defaultdict(list)
        for sid,st in tracks.items():
            for t,f in st.points.items():
                if f.grade not in {3,4,5} or t.hour%6:continue
                for L in leads:
                    q=st.points.get(t+timedelta(hours=L))
                    if q and q.grade in {3,4,5}:universe[sid,L].append((sid,t.strftime(ISO),L))
        actual={}
        if year in (2020,2021):
            file=BASE/'data/jma_2020_track_errors.csv' if year==2020 else DATA/'jma_2021_track_errors.csv'
            union=set(k for keys in universe.values() for k in keys)
            for k,r in unique(read(file)).items():
                if not k[2] or r['initial_best_grade'] not in GRADES:continue
                # Membership in best-track eligible universe checks both endpoints independently.
                if k not in union:continue
                actual[k]=float(r['jma_error_km'])
            for k,e in actual.items():
                if k not in stats:
                    drops.append(dict(year=year,storm_id=k[0],issue_utc=k[1],lead_h=k[2],jma_error_km=e));continue
                rr=stats[k];pair=dict(year=year,storm_id=k[0],storm_name=rr['storm_name'],issue_utc=k[1],lead_h=k[2],valid_utc=rr['valid_utc'],
                            jma_error_km=e,**{m+'_km':float(rr[m+'_km']) for m in model.METHODS})
                paired_all.append(pair)
            for L in leads:
                pairs=[r for r in paired_all if r['year']==year and r['lead_h']==L]
                summary_all.extend([dict(year=year,**r) for r in aligned_stat(pairs,L,'each_lead')])
        for r in tab:
            sid=r['storm_id'];L=int(r['lead_h']);n=int(r['published_n'])
            if year in (2020,2021):
                ee=[e for k,e in actual.items() if k[2]==L and (sid=='ALL' or k[0]==sid)]
                assert len(ee)==n,(year,sid,L,n,len(ee))
                m=float(r['published_mean_km']) if n else None
                assert not n or abs(np.mean(ee)-m)<=1.000001,(year,sid,L,m,ee)
                yearcheck.append(dict(year=year,storm_id=sid,lead_h=L,published_n=n,matched_official_n=len(ee),
                        published_mean_km=m if n else '',recovered_jma_mean_km=np.mean(ee) if ee else ''))
            if sid=='ALL' or not n:continue
            u=universe[sid,L];known=[float(stats[k]['combined_km']) for k in u if k in stats]
            mu=float(r['published_mean_km']);lo=hi=None
            if n>len(u):status='eligible_universe_too_small'
            elif len(known)<len(u):status='baseline_missing_from_possible_issues'
            else:
                lo,hi=bounds(known,n);status='all_eligible_needed' if n==len(u) else 'unknown_subset_bounded'
            observed=None
            if year in (2020,2021):
                vk=[k for k in actual if k[0]==sid and k[2]==L and k in stats]
                observed=float(np.mean([float(stats[k]['combined_km']) for k in vk])) if n==len(vk) else None
                if observed is not None and lo is not None:assert lo-1e-7<=observed<=hi+1e-7
            allbounds.append(dict(year=year,storm_id=sid,storm_name=r['storm_name'],lead_h=L,n=n,candidate_issues=len(u),candidate_issues_with_baseline=len(known),
                   support_status=status,published_jma_mean_km=mu,smallest_possible_baseline_mean_km=lo if lo is not None else '',
                   largest_possible_baseline_mean_km=hi if hi is not None else '',actual_paired_baseline_mean_km=observed if observed is not None else ''))
        for (sid,L),keys in universe.items():
            for k in keys:
                candidates.append(dict(year=year,storm_id=sid,issue_utc=k[1],lead_h=L,
                   combined_km=stats[k]['combined_km'] if k in stats else '',
                   appendix_issue_error_km=actual.get(k,'') if year in (2020,2021) else (spot2019 if year==2019 else aere).get(k,'')))
        for L in leads:
            u=[r for r in allbounds if r['year']==year and r['lead_h']==L];a=next(r for r in tab if r['storm_id']=='ALL' and int(r['lead_h'])==L)
            assert sum(r['n'] for r in u)==int(a['published_n']),(year,L)
            assert abs(sum(r['n']*r['published_jma_mean_km'] for r in u)/int(a['published_n'])-float(a['published_mean_km']))<=1
            ok=[r for r in u if r['smallest_possible_baseline_mean_km']!='']
            nn=sum(r['n'] for r in ok);op=sum(r['n']*r['published_jma_mean_km'] for r in ok)/nn
            low=sum(r['n']*r['smallest_possible_baseline_mean_km'] for r in ok)/nn;high=sum(r['n']*r['largest_possible_baseline_mean_km'] for r in ok)/nn
            same=nn==int(a['published_n'])
            op_mean=float(a['published_mean_km']) if same else op
            annualbounds.append(dict(year=year,lead_h=L,official_annual_n=int(a['published_n']),official_annual_mean_km=a['published_mean_km'],
                      bounded_n=nn,bounded_storms=len(ok),omitted_storm_groups=len(u)-len(ok),jma_mean_on_bounded_groups_rounded_km=op_mean,
                      baseline_mean_lower_km=low,baseline_mean_upper_km=high,
                      lower_gain_allowing_jma_rounding_km=low-op_mean-.5,upper_gain_allowing_jma_rounding_km=high-op_mean+.5,
                      full_season_bound=int(same)))
            # In 2022 the only unsupported model issue is explicitly printed on Aere PDF p.70.
            # Resolve this group with the recorded JMA error and the full eligible key universe.
            if year==2022:
                lowtotal=nn*low;hightotal=nn*high;missing=[]
                for g in u:
                    if g['smallest_possible_baseline_mean_km']!='':continue
                    assert g['storm_id']=='2204' and g['candidate_issues']==g['n']
                    kk=universe['2204',L]
                    unknown=[k for k in kk if k not in stats]; assert len(unknown)==1 and unknown[0] in aere
                    missing.extend(unknown)
                    lowtotal+=sum(float(stats[k]['combined_km']) for k in kk if k in stats)
                    hightotal+=sum(float(stats[k]['combined_km']) for k in kk if k in stats)
                N=int(a['published_n']);ncommon=N-len(missing);opmu=float(a['published_mean_km'])
                # The rounded annual JMA mean can differ by 0.5 km. Removed rounded case errors also have ±0.5 km uncertainty.
                jmid=(N*opmu-sum(aere[k] for k in missing))/ncommon;tol=.5*(N+len(missing))/ncommon
                maxsupport.append(dict(year=year,lead_h=L,official_n=N,support_n=ncommon,omitted_issue_count=len(missing),
                    baseline_lower_km=lowtotal/ncommon,baseline_upper_km=hightotal/ncommon,
                    jma_mean_lower_km=jmid-tol,jma_mean_upper_km=jmid+tol,
                    gain_lower_km=lowtotal/ncommon-jmid-tol,gain_upper_km=hightotal/ncommon-jmid+tol))
    for f,rows in [('paired_2020_2021.csv',paired_all),('paired_year_summary.csv',summary_all),('official_count_checks.csv',yearcheck),
            ('aggregate_bounds_by_storm.csv',allbounds),('aggregate_bounds_by_year.csv',annualbounds),('fit_cutoffs.csv',training),
            ('eligible_issues.csv',candidates),('2022_maximum_comparable_support.csv',maxsupport)]:
        csvwrite(OUT/f,pack(rows))
    if drops:csvwrite(OUT/'official_cases_without_stat_prediction.csv',drops)
    print('Paired 2020/2021',len(paired_all),'unmatched official cases',len(drops))
if __name__=='__main__':main()
