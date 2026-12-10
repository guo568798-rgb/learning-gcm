"""Independent EOF review. Refit EOF winter-block bootstrap in the exact row span.

Run with NumPy. Optionally use SciPy for an independent CDF reader and
byte-for-byte conformance check: python stability.py --scipy
"""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE))
from read_classic import read_nc

def write_csv(name, rows):
    with (HERE/name).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def jdn(y,m,d,gregorian):
    # Integer Julian day number, evaluated at noon; only day differences are used.
    a=(14-m)//12; Y=y+4800-a; M=m+12*a-3
    if gregorian:return d+(153*M+2)//5+365*Y+Y//4-Y//100+Y//400-32045
    return d+(153*M+2)//5+365*Y+Y//4-32083

def load(check_scipy=False):
    p=BASE/"data/hgt_djf.nc";d,_,_=read_nc(p)
    if check_scipy:
        import scipy
        from scipy.io import netcdf_file
        with netcdf_file(p,"r",mmap=False) as f:
            assert set(f.variables)==set(d)
            for k,arr in d.items():
                assert np.array_equal(f.variables[k][:],arr),k
            print("All",len(d),"NetCDF variables equal SciPy",scipy.__version__)
            d={k:v[:].copy() for k,v in f.variables.items()}
    yrs=np.arange(1948,2013)
    origin=jdn(1,1,1,False)
    expected=np.array([[(jdn(int(y-1),12,1,True)-origin)*24,
                        (jdn(int(y),3,1,True)-origin)*24] for y in yrs])
    assert np.array_equal(expected,d["bounds_time"])
    assert np.allclose(np.mean(expected,axis=1),d["time"])
    lat=d["latitude"].astype(float);lon=d['longitude'].astype(float)
    assert np.array_equal(lat,np.arange(20,90.01,2.5)) and np.array_equal(lon,np.arange(-80,40.01,2.5))
    assert d['z'].shape==(65,1,29,49) and d['pressure'][0]==500.
    bounds=d['bounds_latitude'].astype(float)
    ar=np.abs(np.diff(np.sin(np.deg2rad(bounds)),axis=1)[:,0])
    # Grid cell areas from actual boundaries, check proportionality to cos(phi).
    sub=lat<=80; rat=ar[sub]/np.cos(np.deg2rad(lat[sub]))
    assert np.ptp(rat)<1e-12
    h=d['z'][:,0].astype(float)
    assert np.isfinite(h).all() and np.max(abs(h))<1e4
    return h,yrs,lat,lon,ar

def cpc_values(years):
    with (BASE/'data/cpc_nao_1949_2012.csv').open(encoding='utf-8') as f:
        widths=list(csv.DictReader(f))
    months={ (int(r["year"]),k):float(v) for r in widths for k,v in r.items() if k!='year' and float(v)>-99.}
    return np.array([np.mean(tmp) if np.all(np.isfinite(tmp)) else np.nan for tmp in
         [[months.get((y-1,'dec'),np.nan),months.get((y,'jan'),np.nan),months.get((y,'feb'),np.nan)] for y in years]])

def score(h,years,lat,lon,ar,cut=1992,radius=0,drop_first=False):
    use=years>=1948+int(drop_first)
    y=years[use]; tr=(y<=cut);te=~tr; assert tr.sum()>=34
    h=h[use];wlon,wlat=np.meshgrid(lon,lat)
    mask=wlat<=80
    sites=[(37.5,-25.),(65.,-22.5)]
    for la,lo in sites:
        if radius:
            # Spherical cosine theorem rather than Haversine.
            p,l=np.deg2rad(la),np.deg2rad(wlat)
            dist=6371*np.arccos(np.clip(np.sin(p)*np.sin(l)+np.cos(p)*np.cos(l)*np.cos(np.deg2rad(wlon-lo)),-1,1))
            mask &= (dist>radius)
    w=np.sqrt(np.broadcast_to(ar[:,None],wlat.shape)[mask])
    raw=h[:,mask]; x=(raw-raw[tr].mean(0))*w
    u,s,v=np.linalg.svd(x[tr],full_matrices=False)
    sig=(x[tr]@v[0]).std(ddof=1)
    target=x@v[0]/sig
    w2=w*w; so=(wlat[mask]>=32.5)&(wlat[mask]<=47.5);no=wlat[mask]>=60
    dip=np.average(raw[:,so],axis=1,weights=w2[so])-np.average(raw[:,no],axis=1,weights=w2[no])
    sign=1 if np.corrcoef(target[tr],dip[tr])[0,1]>=0 else -1
    target*=sign;v[0]*=sign
    idp=np.array([[np.argmin(np.abs(lat-la)),np.argmin(np.abs(lon-lo))] for la,lo in sites])
    old=h[:,idp[:,0],idp[:,1]]
    obs=old-old[tr].mean(0)
    # With training anomalies, a centered covariance solve suffices (zero intercept).
    beta=np.linalg.solve(obs[tr].T@obs[tr],obs[tr].T@target[tr])
    pred=obs@beta
    cpc=cpc_values(y);valid=te & np.isfinite(cpc)
    target_skill=1-np.sum((x[te]-np.outer(target[te]*sig,v[0]))**2)/np.sum(x[te]**2)
    recon_skill=1-np.sum((x[te]-np.outer(pred[te]*sig,v[0]))**2)/np.sum(x[te]**2)
    loss_pc=sig**2*np.sum((target[te]-pred[te])**2)/np.sum(x[te]**2)
    assert abs(target_skill-recon_skill-loss_pc)<1e-12
    expected=[r for r in json.loads((BASE/'results/metrics.json').read_text()) if r['training_last']==cut and r['exclusion_radius_km']==radius][0]
    cor=float(np.corrcoef(target[te],pred[te])[0,1]); comp=np.corrcoef(cpc[valid],target[valid])[0,1]
    if not drop_first:
        assert abs(expected['scores']['two_site_fit']['correlation']-cor)<5e-6
        assert abs(expected['scores']['two_site_fit']['spatial_skill']-recon_skill)<5e-6
        assert abs(expected['cpc_vs_fullpc_test_corr']-comp)<5e-6
        assert abs(expected['cpc_vs_two_sites_test_corr']-np.corrcoef(cpc[valid],pred[valid])[0,1])<5e-6
    # Descriptive external-period geometry only; test centering has no role in fitting.
    test_svd=np.linalg.svd(x[te]-x[te].mean(0),full_matrices=False)[2]
    angle=lambda q:float(np.rad2deg(np.arccos(np.clip(q,-1,1))))
    between=angle(abs(test_svd[0]@v[0]))
    between2=angle(np.linalg.svd(test_svd[:2]@v[:2].T,compute_uv=False)[-1])
    null=[]
    if cut==1992 and not drop_first:
        # Enumerate longitude-matched pairs at fixed latitudes incl rotations;
        # exclude only the specified pair. Not a null-hypothesis significance test.
        for a in range(len(lon)):
            for b in range(len(lon)):
                if (a,b)==tuple(idp[:,1]):continue
                ss=np.column_stack((h[:,idp[0,0],a],h[:,idp[1,0],b]))
                ss-=ss[tr].mean(0)
                p=ss@np.linalg.lstsq(ss[tr],target[tr],rcond=None)[0]
                null.append(np.corrcoef(p[te],target[te])[0,1])
    row=dict(train_start=int(y[0]),train_last=cut,test_count=int(te.sum()),radius=radius,
        sites=int(mask.sum()),corr=cor,pc_train_fraction=s[0]**2/(s@s),
        reference_cpc_pc_corr=comp,reference_cpc_pred_corr=float(np.corrcoef(cpc[valid],pred[valid])[0,1]),
        field_skill=recon_skill,oracle_field_skill=target_skill,station_pc_loss_field_fraction=loss_pc,
        train_vs_test_EOF1_angle_deg=between,train_vs_test_first2_max_angle_deg=between2,
        location_controls=len(null),exhaustive_controls_median=float(np.median(null)) if null else "",
        fraction_controls_below=float(np.mean(np.array(null)<cor)) if null else "")
    return row,x[tr]

def bootstrap(x,block,draws=2000,seed=19680101):
    # Spatial modes of centered resamples lie exactly inside the original
    # training row space. Compact coordinates eliminate repeated huge SVDs.
    u,s,v=np.linalg.svd(x,full_matrices=False)
    z=u*s
    n=len(x); rng=np.random.default_rng(seed+block)
    rows=[]
    for i in range(draws):
        ix=((rng.integers(0,n,(int(np.ceil(n/block)),1))+np.arange(block))%n).ravel()[:n]
        p=z[ix]-z[ix].mean(0)
        e,h=np.linalg.eigh(p.T@p); order=np.argsort(e)[::-1];e=e[order];h=h[:,order]
        angle=np.degrees(np.arccos(np.clip(abs(h[0,0]),0,1)))
        sub=np.degrees(np.arccos(np.clip(np.linalg.svd(h[:2,:2],compute_uv=False)[-1],0,1)))
        if i==0:
            b=x[ix]-x[ix].mean(0);_,ss,vv=np.linalg.svd(b,full_matrices=False)
            assert abs(abs(v[0]@vv[0])-abs(h[0,0]))<1e-10
            assert np.allclose(e[:2]/e.sum(),ss[:2]**2/(ss@ss),atol=1e-12)
        rows.append((e[0]/e.sum(),e[1]/e.sum(),angle,sub,float(abs(h[1,0])>abs(h[0,0]))))
    vals=np.array(rows); out={}
    for j,label in enumerate(["fraction1","fraction2","angle1_deg","angle2max_deg"]):
        q=np.percentile(vals[:,j],[2.5,50,97.5])
        out.update({label+"_"+k:float(v) for k,v in zip(["q025","median","q975"],q)})
    out.update(mode1_closer_to_reference2_share=float(vals[:,4].mean()),training_fraction1=float(s[0]**2/(s@s)),training_fraction2=float(s[1]**2/(s@s)))
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--scipy",action="store_true");args=ap.parse_args()
    h,years,lat,lon,ar=load(args.scipy)
    rows=[]; samples=[]
    for c in (1982,1992):
        for rad in (0,750):
            for drop in (False,True):
                r,x=score(h,years,lat,lon,ar,c,rad,drop);rows.append(r)
                if c==1992 and not drop:
                    for b in (1,3,5):
                        info=bootstrap(x,b)
                        samples.append(dict(train_last=c,train_n=len(x),radius=rad,draws=2000,block=b,**info))
                        print(rad,b,round(info["angle1_deg_median"],2),round(info["angle1_deg_q975"],2),flush=True)
    write_csv("independent_scores.csv",rows);write_csv("sampling_stability.csv",samples)
if __name__=="__main__": main()
