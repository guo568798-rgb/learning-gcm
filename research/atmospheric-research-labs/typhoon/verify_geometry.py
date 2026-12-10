"""Independent audit and great-circle along/cross-track error decomposition.

The reference great circle joins the verifying location to the issue location.
Components are evaluation diagnostics; they are unavailable at issue time.
"""
import csv,gzip,json
from pathlib import Path
import numpy as np
from track import OUT,R,METHODS,LEADS

def unit_xyz(lat,lon):
    p,l=np.deg2rad(lat),np.deg2rad(lon)
    return np.stack([np.cos(p)*np.cos(l),np.cos(p)*np.sin(l),np.sin(p)],axis=-1)

def components(start_xy,valid_xy,pred_xy):
    # Unit vectors. e1 is initial tangent to observed great circle, e2 points
    # LEFT of motion (example due north: local west). Return cross positive right.
    o=unit_xyz(*start_xy);t=unit_xyz(*valid_xy);p=unit_xyz(*pred_xy)
    proj=lambda x,y:np.einsum('...a,...a->...',x,y)
    norm=np.linalg.norm(np.cross(o,t),axis=-1)
    e2=np.divide(np.cross(o,t),norm[:,None],out=np.zeros_like(o),where=norm[:,None]>1e-9)
    e1=np.cross(e2,o)
    observed=np.arctan2(norm,proj(o,t))
    along=R*(np.arctan2(proj(p,e1),proj(p,o))-observed)
    cross=-R*np.arcsin(np.clip(proj(p,e2),-1,1))
    angle=np.arctan2(np.linalg.norm(np.cross(t,p),axis=-1),proj(t,p))
    invalid=norm<1e-9
    return np.where(invalid,np.nan,along),np.where(invalid,np.nan,cross),R*angle

def main():
    with gzip.open(OUT/'forecasts.csv.gz','rt',encoding='utf8') as f:rows=list(csv.DictReader(f))
    assert len(set((r['storm_id'],r['issue_utc'],r['lead_h']) for r in rows))==len(rows)
    A=lambda field:np.array([float(r[field]) for r in rows])
    origin=A('issue_lat'),A('issue_lon'); truth=A('valid_lat'),A('valid_lon')
    leads=A('lead_h');audit=0.;end=[];case=[]
    for method in METHODS:
        als,crs,aud=components(origin,truth,(A(method+'_lat'),A(method+'_lon')))
        # The CSV stores positions rounded to 1e-5 degree; scores were calculated
        # before rounding. Distances recomputed from them agree to < 1 metre.
        audit=max(audit,float(np.max(abs(aud-A(method+'_km')))))
        for lead in LEADS:
            mask=(leads==lead)&np.isfinite(als)&np.isfinite(crs)
            end.append(dict(lead_h=lead,method=method,n=int(mask.sum()),
                            along_signed_mean_km=float(als[mask].mean()),
                            along_abs_mean_km=float(abs(als[mask]).mean()),
                            cross_signed_right_mean_km=float(crs[mask].mean()),
                            cross_abs_mean_km=float(abs(crs[mask]).mean())))
        for i,r in enumerate(rows):
            if r['storm_id']=='2009' and r['issue_utc']=='2020-09-01 00':
                case.append(dict(lead_h=int(r['lead_h']),method=method,along_signed_km=als[i],cross_signed_right_km=crs[i],
                                 total_geodesic_km=aud[i]))
    assert audit<.001
    for name,records in [('along_cross.csv',end),('maysak_along_cross.csv',case)]:
        with (OUT/name).open('w',encoding='utf8',newline='') as fh:
            w=csv.DictWriter(fh,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    (OUT/'geometry_audit.json').write_text(json.dumps({
        'origin_lead_rows':len(rows),'forecasts_checked':len(rows)*len(METHODS),
        'max_recomputed_distance_difference_km':audit,
        'invalid_stationary_observed_displacements':sum(1 for r in rows if float(r['stationary_km'])<1e-6),
        'positive_along':'overshoot','positive_cross':'right of observed great-circle motion'},indent=2),encoding='utf8')
    print('cross-product distance audit max error [km]:',audit)
    for r in case:
        if r['lead_h']==48 and r['method'] in ('motion','combined'):print(r)

if __name__=='__main__':main()
