"""Compare 2020 and 2021 using a storm-block bootstrap within each season."""
import numpy as np
from collections import defaultdict
from annual import OUT,DATA,LEADS,read,pack,csvwrite,official_table

def execute():
    pairs=read(OUT/'paired_2020_2021.csv');summary=[];by=[]
    for L in LEADS:
        years={}
        for year in (2020,2021):
            gp=defaultdict(list)
            for r in pairs:
                if int(r['year'])==year and int(r['lead_h'])==L:gp[r['storm_id']].append(r)
            ss=[]
            for s,rows in sorted(gp.items()):
                m=np.array([float(r['combined_km']) for r in rows]);j=np.array([float(r['jma_error_km']) for r in rows]);
                ss.append((len(m),m.sum(),j.sum()))
                by.append(dict(year=year,storm_id=s,storm_name=rows[0]['storm_name'],lead_h=L,n=len(m),combined_mean_km=m.mean(),
                          jma_mean_km=j.mean(),combined_minus_jma_km=(m-j).mean(),jma_error_smaller_count=int((j<m).sum())))
            ss=np.asarray(ss);rng=np.random.default_rng(67231+year*10+L)
            sample=rng.integers(0,len(ss),size=(10000,len(ss)))
            n,m,j=ss.sum(axis=0);ns,ms,js=ss[sample].sum(axis=1).T
            years[year]=(m/n-j/n,100*(1-j/m),(ms-js)/ns,100*(1-js/ms),len(ss),int((ss[:,2]>ss[:,1]).sum()),int(n))
        a,b=years.values();d=b[2]-a[2];rr=b[3]-a[3]
        summary.append(dict(lead_h=L,n2020=a[6],n2021=b[6],storms2020=a[4],storms2021=b[4],
                storm_mean_reversals2020=a[5],storm_mean_reversals2021=b[5],
                gain_km_2020=a[0],gain_km_2021=b[0],change_2021_minus_2020_km=b[0]-a[0],
                change_km_bootstrap_lo=np.quantile(d,.025),change_km_bootstrap_hi=np.quantile(d,.975),
                reduction_pct_2020=a[1],reduction_pct_2021=b[1],change_pct_points=b[1]-a[1],
                change_pp_bootstrap_lo=np.quantile(rr,.025),change_pp_bootstrap_hi=np.quantile(rr,.975)))
    csvwrite(OUT/'year_contrast.csv',pack(summary));csvwrite(OUT/'paired_storm_means.csv',pack(by))
    # These two 2019 appendix panels check the candidate-set assumption directly.
    spot=read(DATA/'2019_spot_checks.csv');candidates={(r['storm_id'],r['issue_utc'],r['lead_h']):r for r in read(OUT/'eligible_issues.csv') if r['year']=='2019'}
    ref={(r['storm_id'],r['lead_h']):r for r in official_table(2019)}
    checked=[]
    for s in sorted({r['storm_id'] for r in spot}):
        for L in LEADS:
            grp=[r for r in spot if r['storm_id']==s and int(r['lead_h'])==L]
            rr=ref[s,str(L)];assert len(grp)==int(rr['published_n'])
            if not grp:continue
            j=[];m=[]
            for r in grp:
                k=(s,r['issue_utc'],r['lead_h']);assert candidates[k]['combined_km']!=''
                j.append(float(r['jma_error_km']));m.append(float(candidates[k]['combined_km']))
            assert abs(np.mean(j)-float(rr['published_mean_km']))<=1
            checked.append(dict(storm_id=s,storm_name=rr['storm_name'],lead_h=L,all_published_cases=len(grp),
                        jma_mean_km=np.mean(j),combined_mean_km=np.mean(m),actual_gain_km=np.mean(m)-np.mean(j)))
    csvwrite(OUT/'2019_spot_check_results.csv',pack(checked))
    return summary
if __name__=='__main__':execute()
