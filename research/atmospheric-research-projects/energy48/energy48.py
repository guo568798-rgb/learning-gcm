"""Frozen 48-h comparison in an azimuthal-equidistant plane at each predicted center."""
import csv,gzip,hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
R=6371.;EXPECTED="49f3fb7d736a48dea082b4bd013d911aaad604d96a4a92e986cd07ca80fac419"
def geo(la,lo,lb,ob):
    a,b=np.deg2rad([la,lb]);d=np.deg2rad((ob-lo+180)%360-180);dl=b-a
    h=np.sin(dl/2)**2+np.cos(a)*np.cos(b)*np.sin(d/2)**2
    return 2*R*np.arcsin(np.sqrt(np.clip(h,0,1))),np.arctan2(np.sin(d)*np.cos(b),np.cos(a)*np.sin(b)-np.sin(a)*np.cos(b)*np.cos(d))
def energy(X,Y):
    """Exact energy score for a finite ensemble interpreted as an empirical distribution."""
    spread=.5*np.linalg.norm(X[:,None]-X[None,:],axis=2).mean()
    return np.concatenate([np.linalg.norm(q[:,None]-X[None,:],axis=2).mean(1)-spread for q in np.array_split(Y,max(1,(len(Y)+199)//200))])
def write(p,rows):
    with p.open("w",encoding="utf-8",newline="") as g:
        w=csv.DictWriter(g,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def run():
    inp=ROOT.parent/"cones"/"data"/"hindcasts.csv.gz"
    assert hashlib.sha256(inp.read_bytes()).hexdigest()==EXPECTED
    with gzip.open(inp,"rt",encoding="utf-8") as f:rows=[r for r in csv.DictReader(f) if r["lead_h"]=="48"]
    def col(k):return np.array([float(r[k]) for r in rows])
    sea=col("season").astype(int);storm=np.array([r["storm_id"] for r in rows])
    dist,azi=geo(col("forecast_lat"),col("forecast_lon"),col("verify_lat"),col("verify_lon"))
    leg,back=geo(col("forecast_lat"),col("forecast_lon"),col("lat0"),col("lon0"));heading=back+np.pi
    moved,initback=geo(col("lat0"),col("lon0"),col("lat12"),col("lon12"));heading=np.where(leg<1e-5,initback+np.pi,heading)
    speed=moved/12;X=np.column_stack([dist*np.cos(azi-heading),dist*np.sin(azi-heading)])
    train=sea<=2009;test=sea>=2010;threshold=np.median(speed[train]);group=speed>threshold
    en=np.full((len(rows),3),np.nan);out=ROOT/"outputs";out.mkdir(exist_ok=True)
    members=[];raderr=0.;rng=np.random.default_rng(14919)
    for g in [0,1]:
        ids=np.flatnonzero(train&(group==g));ids=ids[np.argsort(dist[ids])];ix=np.array([rng.choice(a) for a in np.array_split(ids,96)])
        V=X[ix];radius=dist[ix];te=np.flatnonzero(test&(group==g));Y=X[te]
        en[te,0]=energy(V,Y);en[te,2]=energy(-V,Y);rand=[]
        for j in range(16):
            t=rng.uniform(0,2*np.pi,len(ix));cloud=radius[:,None]*np.stack((np.cos(t),np.sin(t)),axis=1)
            raderr=max(raderr,float(np.max(np.abs(np.linalg.norm(cloud,axis=1)-np.linalg.norm(V,axis=1)))))
            rand.append(energy(cloud,Y))
        en[te,1]=np.mean(rand,axis=0)
        for k,i in enumerate(ix):members.append(dict(group=g,index=k,train_storm=storm[i],issue=rows[i]["issue_utc"],along=V[k,0],right=V[k,1],radius=radius[k]))
    key=np.array([f"{y}-{s}" for y,s in zip(sea,storm)])
    sr=[];annual=[]
    for st in np.unique(key[test]):
        m=test&(key==st);a,b,c=en[m].mean(0);sr.append(dict(season=int(sea[m][0]),storm=st,n=int(m.sum()),directed=a,random=b,reverse=c,gain_random=b-a,gain_reverse=c-a))
    for y in range(2010,2023):
        sub=[r for r in sr if r["season"]==y]
        annual.append(dict(season=y,storms=len(sub),cases=sum(r["n"] for r in sub),gain_random=np.mean([r["gain_random"] for r in sub])))
    ns=np.array([r["storms"] for r in annual]);av=np.array([r["gain_random"] for r in annual])
    by=np.random.default_rng(14920).integers(0,len(ns),size=(3000,len(ns)));boot=(ns[by]*av[by]).sum(1)/ns[by].sum(1)
    sm=dict(train_years="2000-2009",test_years="2010-2022",train_n=int(train.sum()),test_n=int(test.sum()),storms=len(sr),threshold_kmh=threshold,
            radial_max_mismatch_km=raderr,source_validation_max_km=float(np.max(abs(dist-col("error_km")))),
            directed_km=np.mean([r["directed"] for r in sr]),random_km=np.mean([r["random"] for r in sr]),reverse_km=np.mean([r["reverse"] for r in sr]),
            random_minus_directed_km=np.average(av,weights=ns),ci95=np.quantile(boot,[.025,.975]).tolist(),positive_years=int((av>0).sum()))
    write(out/"members.csv",members);write(out/"storms.csv",sr);write(out/"years.csv",annual)
    (out/"summary.json").write_text(json.dumps(sm,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(sm,indent=2))
if __name__=="__main__":run()
