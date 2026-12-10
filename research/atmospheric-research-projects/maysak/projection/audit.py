"""Isolate operation ordering at initialization on an unchanged Gaussian grid."""
import csv,json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from track import best_track,candidates,distance,p_reduced,write_table

class Project:
    """Independent weighted QR for the subspace e^(im λ) (1-μ²)^(m/2) p(μ)."""
    def __init__(self,lat,lon,cut):
        mu,self.weights=np.polynomial.legendre.leggauss(len(lat))
        assert np.allclose(lat,np.rad2deg(np.arcsin(mu))) and np.allclose(lon,np.arange(len(lon))*360/len(lon))
        if cut>=min(len(lat),len(lon)//2):raise ValueError("truncation exceeds quadrature grid")
        self.cut=cut;self.nlon=len(lon);self.sqrtw=np.sqrt(self.weights)[:,None]
        self.q=[]
        for m in range(cut+1):
            basis=(1-mu[:,None]**2)**(m/2)*np.polynomial.chebyshev.chebvander(mu,cut-m)
            self.q.append(np.linalg.qr(basis*self.sqrtw,mode="reduced")[0])
    def __call__(self,a):
        if a.ndim>2:return np.stack([self(t) for t in a])
        spec=np.fft.rfft(a,axis=-1);new=np.zeros_like(spec);w=self.sqrtw[:,0]
        for m,q in enumerate(self.q):
            new[:,m]=q@(q.T@(spec[:,m]*w))/w
        return np.fft.irfft(new,n=self.nlon,axis=-1)

def gap(a,i,j):
    return float(np.min(np.delete(a[i-1:i+2,j-1:j+2].ravel(),4))-a[i,j])

def main():
    r,totals,errs=[],[],[]
    truth=best_track()
    with np.load(HERE/"coarse_fields.npz") as d:
        lat,lon=d["latitude"],d["longitude"];phi,ps=d["phi"],d["ps"]
        for k in (5,8,12,16,19,21):
            project=Project(lat,lon,k);pp=project(ps);zz=project(phi)
            if k==21:
                errs.extend([float(abs(pp-d["ps_upstream_t21"]).max()),float(abs(zz-d["phi_upstream_t21"]).max())])
            for t in (275.,290.,305.):
                raw=p_reduced(ps,phi,t)
                cs={"unfiltered":raw,"ps_only":p_reduced(pp,phi,t),"phi_only":p_reduced(ps,zz,t),
                    "both_before":p_reduced(pp,zz,t),"after_reduction":project(raw)}
                for n,h in enumerate(d["lead_hours"]):
                    y,x,_=truth[int(h)];i,j=np.unravel_index(distance(y,x,lat[:,None],lon[None,:]).argmin(),raw[n].shape)
                    for tag,fields in cs.items():
                        field=fields[n];points=candidates(field,lat,lon,"pressure",1.)
                        within=[pt for pt in points if distance(y,x,*pt[:2])<=900.]
                        r.append(dict(cut=k,Tref_K=t,lead_h=int(h),path=tag,anchor_lat=lat[i],anchor_lon=lon[j],
                            pressure_hpa=field[i,j],min_8neighbour_rise_hpa=gap(field,i,j),
                            nearest_candidate_km=min((float(distance(y,x,*p[:2])) for p in points),default=""),
                            n_candidates_within_900km=len(within)))
                    # Diagnose the ordering over the sea-dominated neighbourhood using a static region, all cells.
                    ymask=(lat>=18)&(lat<=44);xmask=(lon>=112)&(lon<=144)
                    a=(cs["both_before"][n]-cs["after_reduction"][n])[np.ix_(ymask,xmask)]
                    totals.append(dict(cut=k,Tref_K=t,lead_h=int(h),region_rmse_hpa=np.sqrt(np.mean(a*a)),
                       anchored_difference_hpa=cs["both_before"][n,i,j]-cs["after_reduction"][n,i,j],
                       anchor_min_rise_both_hpa=gap(cs["both_before"][n],i,j),
                       anchor_min_rise_after_hpa=gap(cs["after_reduction"][n],i,j)))
        # Exact consistency with actual direct GCM state at lead 0, on its archived crop.
        with np.load(HERE.parent/"data/direct.npz") as a:
            la=np.array([np.abs(lat-p).argmin() for p in a["latitude"]]);lo=np.array([np.abs(lon-p).argmin() for p in a["longitude"]])
            errs.extend([float(abs(a["ps_model"][0]-d["ps_upstream_t21"][0][np.ix_(la,lo)]).max()),
                         float(abs(a["phi_model"]-d["phi_upstream_t21"][np.ix_(la,lo)]).max())])
    write_table(HERE/"factorial.csv",r);write_table(HERE/"noncommutation.csv",totals)
    v=dict(qr_vs_core_pressure_Pa=errs[0],qr_vs_core_geopotential_m2_s2=errs[1],
           direct_initial_pressure_vs_upstream_Pa=errs[2],direct_terrain_vs_upstream_m2_s2=errs[3])
    (HERE/"validation.json").write_text(json.dumps(v,indent=2)+"\n")
    for a in r:
        if (a["cut"],a["lead_h"],a["Tref_K"])==(21,0,290.):print(a["path"],a["min_8neighbour_rise_hpa"],a["pressure_hpa"],a["nearest_candidate_km"])
    print(v)
if __name__=="__main__":main()
