"""Controlled grid sampling of a known Gaussian depression. Requires NumPy only."""
import argparse,csv,json,math
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
DEG=6371.0088*np.pi/180; LAT=30.; DEPTH=45.; P0=1010.; SEED=516039
GRIDS=(0.5,2.5,5.625); WIDTHS=(60.,150.,300.); TILTS=(0.,0.006)
CUTS=(0.,0.25,1.,2.); TARGET=100.

def steps(g):return g*DEG*np.cos(np.deg2rad(LAT)),g*DEG

def center(h,tilt,depth=DEPTH):
    """Continuous local minimum of the full pressure field, not its far-field infimum."""
    a=np.log(2)/h**2
    if tilt==0.:return 0.,P0-depth
    left,right=0.,1/np.sqrt(2*a)
    deriv=lambda q:2*depth*a*q*np.exp(-a*q*q)-tilt
    if deriv(right)<=0:raise ValueError("Background removes the local minimum")
    for _ in range(65):
        mid=(left+right)/2
        if deriv(mid)>0:right=mid
        else:left=mid
    x=-(left+right)/2
    return x,P0-depth*np.exp(-a*x*x)+tilt*x

def erf(x):
    return np.fromiter((math.erf(v) for v in x.ravel()),float,count=x.size).reshape(x.shape)

def factor(x,d,a,mode):
    if mode=="point":return np.exp(-a*x*x)
    if mode!="area":raise ValueError(mode)
    u=np.sqrt(a);return np.sqrt(np.pi)/(2*u*d)*(erf((x+d/2)*u)-erf((x-d/2)*u))

def sample(phases,g,h,tilt,mode,extent=3,depth=DEPTH):
    dx,dy=steps(g);a=np.log(2)/h**2;indices=np.arange(-extent,extent+1)
    x=(indices[None,:]+phases[:,0,None])*dx
    y=(indices[None,:]+phases[:,1,None])*dy
    fx=factor(x,dx,a,mode);fy=factor(y,dy,a,mode)
    pressure=P0+tilt*x[:,None,:]-depth*fy[:,:,None]*fx[:,None,:]
    return x,y,pressure,fx[:,extent]*fy[:,extent]

NEIGH=[(di,dj) for di in (-1,0,1) for dj in (-1,0,1) if (di,dj)!=(0,0)]
QX,QY=np.meshgrid([-1.,0.,1.],[-1.,0.,1.])
DESIGN=np.stack([np.ones(9),QX.ravel(),QY.ravel(),(QX**2).ravel(),
                 (QX*QY).ravel(),(QY**2).ravel()],axis=1)
PINV=np.linalg.pinv(DESIGN)

def vertex(patch):
    z=patch.reshape(-1,9)
    # Subtract the center to limit cancellation; offsets use grid units.
    coef=(z-z[:,4,None])@PINV.T
    gx,gy=coef[:,1],coef[:,2];a,b,c=2*coef[:,3],coef[:,4],2*coef[:,5];det=a*c-b*b
    matrix_ok=(a>1e-10)&(c>1e-10)&(det>1e-12)
    u=np.full(len(z),np.nan);v=u.copy()
    u[matrix_ok]=(-c[matrix_ok]*gx[matrix_ok]+b[matrix_ok]*gy[matrix_ok])/det[matrix_ok]
    v[matrix_ok]=(b[matrix_ok]*gx[matrix_ok]-a[matrix_ok]*gy[matrix_ok])/det[matrix_ok]
    good=matrix_ok&(np.abs(u)<=.5)&(np.abs(v)<=.5)
    return u,v,good

def detect(x,y,p,cut,dx,dy,xtrue,ptrue):
    n,nr,nc=p.shape;rr,cc=nr-2,nc-2;z=p[:,1:-1,1:-1]
    gaps=np.full(z.shape,np.inf)
    for di,dj in NEIGH:
        np.minimum(gaps,p[:,1+di:1+di+rr,1+dj:1+dj+cc]-z,out=gaps)
    eligible=(gaps>0)&(gaps>=cut)
    counts=eligible.sum(axis=(1,2));idx=np.argmin(np.where(eligible,z,np.inf).reshape(n,-1),axis=1)
    i,j=1+idx//cc,1+idx%cc;batch=np.arange(n)
    px,py=x[batch,j],y[batch,i];raw=np.hypot(px-xtrue,py)
    patches=np.stack([p[batch,i+di,j+dj] for di in (-1,0,1) for dj in (-1,0,1)],axis=1)
    u,v,good=vertex(patches);found=counts>0;good &= found
    sub=np.hypot(px+u*dx-xtrue,py+v*dy)
    return dict(count=counts,found=found,good=good,raw=raw,sub=sub,
                dpressure=p[batch,i,j]-ptrue,x=px,y=py,edge=found&((i==1)|(j==1)|(i==nr-2)|(j==nc-2)))

def quant(arr,q):return float(np.quantile(arr,q)) if len(arr) else None
def frac(a):return float(a.mean()) if len(a) else None
def summarize(d,depth_fraction):
    f,g,r,s=d["found"],d["good"],d["raw"],d["sub"]
    final_error=np.where(g,s,r)
    return dict(n_phases=len(f),detected=int(f.sum()),detected_frac=frac(f),
        miss_frac=frac(~f),multiple_candidates=int((d["count"]>1).sum()),edge_candidates=int(d["edge"].sum()),
        raw_med_km=quant(r[f],.5),raw_p90_km=quant(r[f],.9),fit_accepted=int(g.sum()),
        fit_accept_given_detected=frac(g[f]),fit_med_km=quant(s[g],.5),
        raw_med_on_fit_subset_km=quant(r[g],.5),fit_improved_given_accepted=frac((s<r)[g]),
        end_to_end_within_100km=frac(f&(final_error<=TARGET)),pressure_bias_med_hpa=quant(d["dpressure"][f],.5),
        nearest_core_node_mean_depth_pct=100*frac(depth_fraction))

def quadrature_audit():
    rng=np.random.default_rng(3161);xg,w=np.polynomial.legendre.leggauss(48)
    out=[]
    for g in GRIDS:
        dx,dy=steps(g)
        for h in WIDTHS:
            a=np.log(2)/h**2
            # Compare analytic rectangle integral to product Gauss-Legendre
            # integration of the 2-D pressure written without error functions.
            errs=[]
            for x,y in rng.uniform(-1.3,1.3,(36,2))*[dx,dy]:
                analytic=P0+.006*x-DEPTH*factor(np.array([x]),dx,a,"area")[0]*factor(np.array([y]),dy,a,"area")[0]
                xx=x+xg[None,:]*dx/2;yy=y+xg[:,None]*dy/2
                pp=P0+.006*xx-DEPTH*np.exp(-a*(xx**2+yy**2))
                numerical=np.sum(pp*w[:,None]*w[None,:])/4
                errs.append(abs(analytic-numerical))
            out.append(dict(grid_deg=g,half_width_km=h,random_cells=36,quadrature_nodes_per_axis=48,
                            max_abs_pressure_error_hpa=float(max(errs))))
    return out

def put(name,rows):
    with (ROOT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator="\n");w.writeheader()
        for r in rows:w.writerow({k:format(v,'.12g') if isinstance(v,(float,np.floating)) else v for k,v in r.items()})

def run(n=8192):
    rng=np.random.default_rng(SEED);ph=rng.uniform(-.5,.5,(n,2))
    rows=[];nulls=[]
    for g in GRIDS:
        dx,dy=steps(g)
        for h in WIDTHS:
            for tilt in TILTS:
                truth,pt=center(h,tilt)
                for mode in ("point","area"):
                    x,y,p,rf=sample(ph,g,h,tilt,mode)
                    for cut in CUTS:
                        res=detect(x,y,p,cut,dx,dy,truth,pt)
                        rows.append(dict(grid_deg=g,dx_km=dx,dy_km=dy,half_width_km=h,
                            tilt_hpa_per_100km=tilt*100,mode=mode,cut_hpa=cut,true_min_x_km=truth,
                            true_min_hpa=pt,**summarize(res,rf)))
        for tilt in TILTS:
            x,y,p,_=sample(ph[:100],g,150.,tilt,"point",depth=0)
            d=detect(x,y,p,0.,dx,dy,0.,P0)
            nulls.append(dict(grid_deg=g,tilt_hpa_per_100km=tilt*100,phases=len(p),
                              false_detections=int(d["found"].sum())))
    put("phase_sweep.csv",rows);put("no_low_control.csv",nulls)
    audits=quadrature_audit();put("integration_check.csv",audits)
    from sampling_plot import plot
    plot(rows,ROOT/"sampling.svg")
    (ROOT/"settings.json").write_text(json.dumps(dict(seed=SEED,phases=n,half_width_km=WIDTHS,
        grids_deg=GRIDS,tilt_hpa_km=TILTS,depth_hpa=DEPTH,p0_hpa=P0,cuts_hpa=CUTS,
        latitude_deg=LAT,phase_design="independent uniform on [-0.5,0.5)^2, shared across all scenarios",
        scenario_count=len(rows),numpy=np.__version__,radius_km=6371.0088),indent=2)+"\n",encoding="utf-8")
    return rows

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--phases",type=int,default=8192)
    N=parser.parse_args().phases
    if N<100:parser.error("Use at least 100 phases")
    run(N)
