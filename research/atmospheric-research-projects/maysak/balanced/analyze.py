"""Pre-specified paired adjustment measures and unchanged JMA feature verification."""
from pathlib import Path
import sys,json,csv
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent))
from track import distance,best_track,candidates,vorticity,p_reduced,link,write_table
from subgrid import vertex
from integrate import LAT,LON,A,W

def main():
    out=HERE/'results';out.mkdir(exist_ok=True)
    fields={}; meta={}
    for tag in ('P0W0','P1W0','P0W1','P1W1'):
        with np.load(HERE/'fields'/(tag+'.npz')) as z:fields[tag]={k:z[k] for k in z.files}
        meta[tag]=json.loads((HERE/'fields'/(tag+'.json')).read_text())
    ref=fields['P0W0'];la,lo,hs=ref['latitude'],ref['longitude'],ref['hours']
    rng=distance(LAT,LON,la[:,None],lo[None,:]);i0,j0=np.unravel_index(rng.argmin(),rng.shape)
    local=(rng<=1600)*np.cos(np.deg2rad(la[:,None]))
    def rms(a):ok=np.isfinite(a)&(local>0);return float(np.sqrt((a[ok]**2*local[ok]).sum()/local[ok].sum()))
    truth=best_track();track=[];metrics=[];summ=[];inter=[];breaks=[];centroids=[]
    keep=np.array([int(h)%6==0 for h in hs]);six=hs[keep]
    for tag,a in fields.items():
        p=p_reduced(a['ps'],a['phi'],290);z=vorticity(a['u850'],a['v850'],la,lo)*1e5
        summary={'run':tag}
        for nm,flds in [('pressure',p[keep]),('vorticity',z[keep])]:
            cans=[candidates(v,la,lo,nm,1.) for v in flds];pts=link(cans,six)
            summary[nm+'_fixes']=sum(x is not None for x in pts)
            for h,field,pt in zip(six,flds,pts):
                rr=dict(run=tag,feature=nm,hour=int(h),detected=int(pt is not None),lat='',lon='',JMA_error_km='',subgrid_lat='',subgrid_lon='',subgrid_JMA_error_km='')
                if pt:
                    rr.update(lat=pt[0],lon=pt[1],JMA_error_km=float(distance(*pt[:2],*truth[int(h)][:2])))
                    if nm=='vorticity':
                        i,j=np.abs(la-pt[0]).argmin(),np.abs(lo-pt[1]).argmin();v=vertex(field,la,lo,i,j)
                        if v:rr.update(subgrid_lat=v[0],subgrid_lon=v[1],subgrid_JMA_error_km=float(distance(*v,*truth[int(h)][:2])))
                if int(h) in (0,6,24,48):
                    summary[f'{nm}_error_{h}h_km']=rr['JMA_error_km']
                    if nm=='vorticity':summary[f'{nm}_subgrid_error_{h}h_km']=rr['subgrid_JMA_error_km']
                track.append(rr)
            for j,pt in enumerate(pts):
                if pt is None:
                    anchor=pts[j-1][:2] if j else (26.9,126.)
                    radi=650+35*6 if j else 900
                    nearest=min((float(distance(*anchor,*v[:2])) for v in cans[j]),default=None)
                    breaks.append(dict(run=tag,feature=nm,first_missing_hour=int(six[j]),n_candidates_in_domain=len(cans[j]),
                                       nearest_to_last_fix_km=nearest,allowed_radius_km=radi))
                    break
            if pts[0] and pts[-1]:
                summary[nm+'_feature_travel_0_48h_km']=float(distance(*pts[0][:2],*pts[-1][:2]))
            else:summary[nm+'_feature_travel_0_48h_km']=''
        center0=None
        for n,h in enumerate(hs):
            dp=(a['ps'][n]-ref['ps'][n])/100;du=a['u850'][n]-ref['u850'][n];dv=a['v850'][n]-ref['v850'][n]
            dd=(a['div850'][n]-ref['div850'][n])*1e5
            # Location of the intervention's wind response, independent of
            # track and truth. Use the same fixed analysis box at all hours.
            box=(la[:,None]>=18)&(la[:,None]<=44)&(lo[None,:]>=112)&(lo[None,:]<=144)
            latr,lonr=np.deg2rad(la[:,None]),np.deg2rad(lo[None,:])
            mask=np.isfinite(du)&np.isfinite(dv)&box
            wt=np.where(mask,du*du+dv*dv,0)*np.cos(latr)
            if wt.sum()>1e-20:
                xyz=np.array([(wt*np.cos(latr)*np.cos(lonr)).sum(),(wt*np.cos(latr)*np.sin(lonr)).sum(),
                              (wt*np.sin(latr)).sum()])
                cen=(float(np.rad2deg(np.arctan2(xyz[2],np.hypot(*xyz[:2])))),float(np.rad2deg(np.arctan2(xyz[1],xyz[0]))%360))
                if center0 is None:center0=cen
                centroids.append(dict(run=tag,hour=int(h),response_lat=cen[0],response_lon=cen[1],
                                      displacement_from_own_launch_km=float(distance(*center0,*cen))))
            r=dict(run=tag,hour=int(h),launch_point_ps_anomaly_hPa=float(dp[i0,j0]),
                   regional_RMS_ps_anomaly_hPa=rms(dp),regional_RMS_wind850_anomaly_m_s=rms(np.sqrt(du*du+dv*dv)),
                   regional_RMS_div850_anomaly_1eminus5_s_inv=rms(dd))
            metrics.append(r)
            if h in (0,6,48):
                for k,v in list(r.items())[2:]:summary[f'{k}_{h}h']=v
        summary['initial_regional_dry_wind_accel_m_s_h']=meta[tag]['regional_dry_perturbation_accel_rms_m_s_per_hour']
        summ.append(summary)
    for n,h in enumerate(hs):
        def I(k):return fields['P1W1'][k][n]-fields['P1W0'][k][n]-fields['P0W1'][k][n]+ref[k][n]
        inter.append(dict(hour=int(h),RMS_factorial_interaction_ps_hPa=rms(I('ps')/100),
                          RMS_factorial_interaction_wind850_m_s=rms(np.sqrt(I('u850')**2+I('v850')**2))))
    validate={}
    for tag,n in [('P0W0','delta+0_s550'),('P1W0','delta-12_s900')]:
        with np.load(HERE.parent/'perturbation'/'fields'/(n+'.npz')) as old:
            for k in ('ps','u850','v850'):
                a=fields[tag][k][keep];b=old[k];d=float(np.nanmax(abs(a-b)))
                assert np.array_equal(np.isfinite(a),np.isfinite(b))
                validate[tag+'_vs_archived_max_abs_'+k]=d
                assert d<(1e-5 if k=='ps' else 1e-7),(tag,k,d)
    assert abs(inter[0]['RMS_factorial_interaction_ps_hPa'])<1e-12
    # Fixed-pressure wind interpolation changes when ps changes, so an 850 hPa
    # interaction need not vanish at t=0 even though sigma-level increments add.
    for f,r in [('adjustment.csv',metrics),('track.csv',track),('summary.csv',summ),('interaction.csv',inter),
                ('first_missing.csv',breaks),('wind_response_centroid.csv',centroids)]:
        write_table(out/f,r)
    validate['JMA_reference_0_48h_travel_km']=float(distance(*truth[0][:2],*truth[48][:2]))
    (out/'validation.json').write_text(json.dumps(validate,indent=2)+'\n')
    print(json.dumps(validate,indent=2))
if __name__=='__main__':main()
