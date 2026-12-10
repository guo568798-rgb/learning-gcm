"""Parcel thermodynamics on measured soundings. Python 3 + NumPy."""
from pathlib import Path
import csv,math,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
FILES={"Nanjing":"58238_2014071112_uwyo.txt","Norman":"20110522_OUN_12Z.txt"}
RD=287.05; RV=461.52; CP=1004.67; EPS=RD/RV; K=RD/CP; LV=2500840.
TREF=273.16; CDIFF=4219.4-1860.; E0=6.11657

def es(t):
    """Liquid-water saturation pressure (hPa), Ambaum heat-capacity formulation."""
    latent=LV-CDIFF*(t-TREF)
    return E0*(TREF/t)**(CDIFF/RV)*np.exp((LV/TREF-latent/t)/RV)

def mix(p,t):
    e=es(t);return EPS*e/(p-e)

def tv(t,r):return t*(1+r/EPS)/(1+r)

def lcl(p0,t0,r0):
    if r0>=mix(p0,t0)-1e-10:return 0.
    left,right=0.,2.5
    for _ in range(55):
        x=(left+right)/2
        if mix(p0*np.exp(-x),t0*np.exp(-K*x))>r0:left=x
        else:right=x
    return (left+right)/2

def rhs(x,t,p0):
    p=p0*math.exp(-x);r=mix(p,t)
    return -(RD*t+LV*r)/(CP+LV**2*r*EPS/(RD*t**2))

def step(x,t,dx,p0):
    k1=rhs(x,t,p0);k2=rhs(x+dx/2,t+dx*k1/2,p0)
    k3=rhs(x+dx/2,t+dx*k2/2,p0);k4=rhs(x+dx,t+dx*k3,p0)
    return t+dx*(k1+2*k2+2*k3+k4)/6

def moist(p0,t0,p1,maxstep=.003):
    x=0.;t=t0;end=math.log(p0/p1)
    for i in range(max(1,math.ceil(end/maxstep))):
        dx=end/max(1,math.ceil(end/maxstep));t=step(x,t,dx,p0);x+=dx
    return t

def read(name):
    out=[]
    for line in (ROOT/FILES[name]).read_text(encoding="utf-8").splitlines():
        try:p,z,t=map(float,(line[:7],line[7:14],line[14:21]))
        except ValueError:continue
        if p<100 or p>1060:continue
        try:td=float(line[21:28])+273.15
        except ValueError:td=np.nan
        if out and p==out[-1][0]:continue
        out.append((p,z,t+273.15,td))
    a=np.array(out)
    if not np.all(np.diff(a[:,0])<0) or not np.all(np.diff(a[:,1])>0):raise ValueError("Unordered observations")
    if np.any(a[:,3]>a[:,2]+.05):raise ValueError("Invalid dewpoint")
    return a

def prepare(obs,grid,humidity,cut=None):
    obs=obs.copy()
    if cut:obs=obs[obs[:,0]>=cut]
    if humidity=="strict":
        missing=np.flatnonzero(np.isnan(obs[:,3]))
        if len(missing):obs=obs[:missing[0]]
    if grid=="mandatory":
        keep=np.isin(obs[:,0],(1000,925,850,700,500,400,300,250,200,150,100))
        keep[[0,-1]]=True;obs=obs[keep]
    elif grid=="stride3":obs=obs[sorted(set(range(0,len(obs),3))|{len(obs)-1})]
    p,z,t,td=obs.T
    r=np.where(np.isfinite(td),mix(p,td),mix(p,t) if humidity=="saturated" else 0.)
    return p,z,t,r

def mixed(p,t,r,depth):
    if not depth:return t[0],r[0]
    if p[-1]>p[0]-depth:raise ValueError("Layer too shallow")
    if hasattr(np,"trapezoid"):integral=np.trapezoid
    else:integral=np.trapz
    sel=(p>p[0]-depth);q=np.r_[p[sel],p[0]-depth]
    theta=t*(1000/p)**K
    def add_top(v):return np.r_[v[sel],np.interp(q[-1],p[::-1],v[::-1])]
    mt=-integral(add_top(theta),q)/depth
    mr=-integral(add_top(r),q)/depth
    return mt*(p[0]/1000)**K,mr

def energy(x,d,xl):
    """First positive above LCL, last equilibrium or explicitly open top.
    d is in K (virtual or temperature excess). Integrate in -log(p/p0).
    """
    roots=[]
    for a,b,u,v in zip(x[:-1],x[1:],d[:-1],d[1:]):
        if u*v<0:roots.append(a+(b-a)*(-u)/(v-u))
    grid=np.unique(np.r_[x,roots,xl if x[0]<=xl<=x[-1] else []])
    dv=np.interp(grid,x,d);mid=(dv[1:]+dv[:-1])/2
    area=RD*mid*np.diff(grid)
    positive=(mid>1.e-7)&(grid[:-1]>=xl-1e-10)
    idx=np.flatnonzero(positive)
    if not len(idx):
        return dict(status="no_LFC_in_observed_column",lfc=None,el=None,cape=0.,cin=None,cape_signed=0.,cin_signed=None,lobes=0,main_lfc=None,cin_to_main=None)
    j,k=idx[0],idx[-1];open_top=(k==len(mid)-1 and dv[-1]>1e-7)
    first=np.flatnonzero(positive&~np.r_[False,positive[:-1]])
    last=np.flatnonzero(positive&~np.r_[positive[1:],False])
    main=int(first[np.argmax([np.sum(area[i:k1+1]) for i,k1 in zip(first,last)])])
    n_lobes=len(first)
    return dict(status="open_top" if open_top else "closed",lfc=grid[j],el=None if open_top else grid[k+1],
                cape=float(np.sum(area[positive])),cin=float(np.minimum(area[:j],0).sum()),
                cape_signed=float(area[j:k+1].sum()),cin_signed=float(min(0,area[:j].sum())),lobes=n_lobes,
                main_lfc=grid[main],cin_to_main=float(np.minimum(area[:main],0).sum()))

def diagnose(obs,grid="native",humidity="dry",depth=0,virtual=True,cut=None,dx=.002):
    p,z,t,r=prepare(obs,grid,humidity,cut);p0=p[0];xp=np.log(p0/p)
    tp0,rp0=mixed(p,t,r,depth);xl=lcl(p0,tp0,rp0)
    x=np.unique(np.r_[np.linspace(0,xp[-1],math.ceil(xp[-1]/dx)+1),xp,xl if xl<=xp[-1] else []])
    pressure=p0*np.exp(-x);te=np.interp(x,xp,t);re=np.interp(x,xp,r)
    tp=tp0*np.exp(-K*x);rp=np.full(x.shape,rp0)
    for i in np.flatnonzero(x>xl+1e-12):
        tp[i]=step(x[i-1],tp[i-1],x[i]-x[i-1],p0)
        rp[i]=mix(pressure[i],tp[i])
    d=(tv(tp,rp)-tv(te,re)) if virtual else tp-te
    e=energy(x,d,xl)
    hp=lambda q:None if q is None else p0*np.exp(-q)
    height=lambda q:None if q is None or q>xp[-1] else float(np.interp(q,xp,z)-z[0])
    summary=dict(grid=grid,humidity=humidity,parcel="surface" if depth==0 else f"ML{depth}",virtual=int(virtual),
        levels=len(p),top_hpa=p[-1],status=e["status"],T0_C=tp0-273.15,r0_gkg=rp0*1000,
        LCL_hpa=hp(xl),LCL_m_AGL=height(xl),LFC_hpa=hp(e["lfc"]),LFC_m_AGL=height(e["lfc"]),
        EL_hpa=hp(e["el"]),EL_m_AGL=height(e["el"]),positive_lobes=e["lobes"],
        CAPE_Jkg=e["cape"],CIN_Jkg=e["cin"],signed_CAPE_Jkg=e["cape_signed"],signed_CIN_Jkg=e["cin_signed"],
        largest_lobe_LFC_hpa=hp(e["main_lfc"]),negative_to_largest_lobe_Jkg=e["cin_to_main"])
    return summary,np.stack((pressure,te,tp,d,np.interp(x,xp,z)-z[0]),axis=1)

def save(name,rows):
    with (ROOT/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator="\n");w.writeheader()
        for r in rows:w.writerow({k:round(float(v),5) if isinstance(v,(float,np.floating)) else v for k,v in r.items()})

def run():
    rows=[];profs={}; qc=[]; diff=[]; checks=[]
    for name in FILES:
        obs=read(name)
        qc.append(dict(station=name,rows_T=len(obs),rows_dewpoint=int(np.isfinite(obs[:,3]).sum()),surface_hpa=obs[0,0],
                    top_T_hpa=obs[-1,0],top_Td_hpa=obs[np.isfinite(obs[:,3])][-1,0],
                    local_sha256=hashlib.sha256((ROOT/FILES[name]).read_bytes()).hexdigest()))
        for grid in ("native","stride3","mandatory"):
            for depth in (0,50,100):
                for virt in (True,False):
                    for hum in (("dry","strict","saturated") if name=="Nanjing" else ("dry",)):
                        a,pr=diagnose(obs,grid,hum,depth,virt);rows.append(dict(station=name,**a))
                        if grid=="native" and hum=="dry" and virt:
                            profs[name,depth]=pr
                if grid=="native":
                    a,_=diagnose(obs,depth=depth);b,_=diagnose(obs,depth=depth,dx=.001)
                    diff.append(dict(station=name,parcel=a["parcel"],
                        step_ln_p=.002,half_step=.001,CAPE_change=b["CAPE_Jkg"]-a["CAPE_Jkg"],
                        CIN_change=(b["CIN_Jkg"]-a["CIN_Jkg"]) if a["CIN_Jkg"] is not None and b["CIN_Jkg"] is not None else None))
    save("diagnostics.csv",rows);save("profile_qc.csv",qc);save("step_check.csv",diff)
    # Store evaluated diagnostics separately from observational source heights.
    pr_rows=[]
    for (station,depth),curve in profs.items():
        for pr,te,tp,d,z in curve:
            pr_rows.append(dict(station=station,parcel="surface" if depth==0 else f"ML{depth}",
                p_hpa=pr,z_m_AGL=z,environment_C=te-273.15,parcel_C=tp-273.15,delta_Tv_K=d))
    save("native_parcel_profiles.csv",pr_rows)
    def add(station,method,key,ours,ref):
        checks.append(dict(station=station,ours_method=method,metric=key,calculated=ours,
                           published=ref,difference=ours-ref))
    n=read("Norman")
    v,_=diagnose(n); t,_=diagnose(n,virtual=False)
    for k,reference,method,r in [("CAPE_Jkg",3297.18,"surface_virtual",v),("CIN_Jkg",-128.30,"surface_virtual",v),
            ("LCL_hpa",949.00,"surface",v),("LFC_hpa",735.84,"surface_T_crossing",t),
            ("EL_hpa",194.83,"surface_T_crossing",t)]:
        add("Norman",method,k,r[k],reference)
    n=read("Nanjing")
    last=n[0,0]-np.interp(n[0,1]+500,n[:,1],n[:,0])
    for virt,ref in [(False,(2260.31,-9.94,872.21,124.35)),(True,(2537.56,-3.89,884.74,123.28))]:
        a,_=diagnose(n,depth=last,virtual=virt)
        for k,vref in zip(("CAPE_Jkg","CIN_Jkg","LFC_hpa","EL_hpa"),ref):
            add("Nanjing","bottom_500m_dpweighted_"+("virtual" if virt else "T"),k,a[k],vref)
        if virt:add("Nanjing","bottom_500m_dpweighted","LCL_hpa",a["LCL_hpa"],895.46)
    save("published_benchmarks.csv",checks)
    refs=[(925.,5.),(850.,.99635104),(700.,-8.88958079),(500.,-28.38862857),(300.,-60.12003999),(200.,-83.34321585)]
    compare=[]
    for p,t in refs:
        got=moist(925.,278.15,p)-273.15
        compare.append(dict(p_hpa=p,metpy_C=t,calc_C=got,error_K=got-t))
    save("moist_benchmark.csv",compare)
    from view import draw
    draw(profs,rows,ROOT/"buoyancy.svg")
    return rows

if __name__=="__main__":run()
