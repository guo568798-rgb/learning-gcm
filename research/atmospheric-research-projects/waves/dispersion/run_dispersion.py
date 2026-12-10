"""Year-blocked Kelvin ridge experiment; reuses frozen observations, not main outputs."""
from pathlib import Path
import argparse,csv,json,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from run import load_data
from spectra import axes,parity,per_window,temporal
from figures import svg,txt,line
from ridge import SPEEDS,FIXED,G,DEFAULT_K,score_cube,diagno,fold,simulate
from ray_demo import experiment as ray_experiment

def save_csv(path,rows):
    with path.open("w",encoding="utf-8",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def yearly_powers(raw,dates,lat,w):
    years=np.arange(2000,2005);v=[]
    for yr in years:
        inside=dates.astype("datetime64[Y]")==np.datetime64(str(yr),"Y")
        s,_,wt=parity(raw[inside],lat)
        starts=np.arange(0,len(s)-w+1,w//2)
        z=temporal(s,w,starts)
        v.append(per_window(z,wt).mean(0))
    return np.array(v)
def graph(out,curves,folds,sim):
    colors=["#3275af","#b2572b","#25856e","#98659f","#ad7f17"]
    items=[txt(30,38,"Do Kelvin-like ridge speeds transfer across years?",26,bold=True),
        txt(31,66,"NOAA OLR, 2000–2004   /   eastward k = 3–7   /   scores relative to neighboring frequencies",14),
        txt(45,111,"A. Observed score against candidate speed",17,bold=True),
        txt(538,111,"B. Scores on each held-out year",17,bold=True)]
    x0,y0,w,h=66,144,395,250
    ymin=min(-.20,float(curves[:,0].min())-.03);ymax=max(.30,float(curves[:,0].max())+.03)
    xx=lambda c:x0+(c-10)/14*w
    yy=lambda s:y0+h-(s-ymin)/(ymax-ymin)*h
    for v in np.arange(np.ceil(ymin*5),np.floor(ymax*5)+1)/5:
        items += [line(x0,yy(v),x0+w,yy(v),"#c7d2d8"),txt(x0-5,yy(v)+4,f"{v:.1f}",11,"end")]
    for c in [10,12,14,16,18,20,22,24]:
        items.append(txt(xx(c),y0+h+18,str(c),12,"middle"))
    items += [line(xx(FIXED),y0,xx(FIXED),y0+h,"#596875",1,"4 3"),txt(x0,y0+h+42,"Ground-relative speed (m/s); vertical marker = 25 m depth",12)]
    for i,series in enumerate(curves[:,0]):
        pts=" ".join(f"{xx(c):.1f},{yy(s):.1f}" for c,s in zip(SPEEDS,series))
        items.append(f'<polyline points="{pts}" fill="none" stroke="{colors[i]}" stroke-width="1.8"/>')
        xleg=x0+i*78;items.extend([line(xleg,464,xleg+16,464,colors[i],2.7),txt(xleg+19,468,str(2000+i),11)])
    l=560;r=915;top=145;bt=390
    ys=[d[key] for d in folds for key in ["east","west","fixed_east"]]
    sl=min(-.25,min(ys)-.04);sh=max(.4,max(ys)+.04)
    Y=lambda v:bt-(v-sl)/(sh-sl)*(bt-top)
    for v in np.arange(np.ceil(sl*5),np.floor(sh*5)+1)/5:
        items.extend([line(l,Y(v),r,Y(v),"#c7d2d8"),txt(l-6,Y(v)+4,f"{v:.1f}",11,"end")])
    for i,d in enumerate(folds):
        x=l+30+i*73
        for dx,key,cc in [(-9,"east","#1b7287"),(0,"fixed_east","#ce7c25"),(9,"west","#8a719c")]:
            items.append(f'<circle cx="{x+dx}" cy="{Y(d[key]):.1f}" r="4.8" fill="{cc}"/>')
        items.append(txt(x,411,str(2000+i),12,"middle"))
    for j,(s,cc) in enumerate([("trained east","#1b7287"),("fixed east","#ce7c25"),("mirror west","#8a719c")]):
        x=l+j*110;items.extend([f'<circle cx="{x}" cy="438" r="4.7" fill="{cc}"/>',txt(x+9,442,s,12)])
    items.extend([txt(36,510,"A positive score indicates a local bulge in log spectral power. Panels show descriptive scores, not confidence limits.",13),
            txt(36,534,"Each fitted marker in B uses the speed chosen on four other years. The fixed speed is 15.66 m/s.",13)])
    svg(out/"ridge_transfer.svg",970,556,items,"Kelvin ridge selection with held-out year comparisons")

def run(out):
    out.mkdir(exist_ok=True,parents=True)
    raw,lat,lon,dates=load_data(HERE.parent/"data"/"olr.npz")
    pp={w:yearly_powers(raw,dates,lat,w) for w in (96,128,160)}
    rows=[];sense=[];curve_rows=[];chrono=[]
    cases=[("main",128,DEFAULT_K,.22),("window96",96,DEFAULT_K,.22),("window160",160,DEFAULT_K,.22),
           ("k3_to_5",128,np.arange(3,6),.22),("k5_to_7",128,np.arange(5,8),.22),
           ("flank016",128,DEFAULT_K,.16),("flank030",128,DEFAULT_K,.30)]
    for name,w,ks,offset in cases:
        f,k=axes(w,len(lon));cube=score_cube(pp[w],f,k,ks,offset=offset);curves=diagno(cube)
        these=[]
        for y in range(5):
            train=np.delete(np.arange(5),y);r=fold(cube,train,y);r.pop("index")
            row=dict(case=name,test_year=2000+y,trained_years=" ".join(str(2000+t) for t in train),**r)
            rows.append(row);these.append(row)
        sense.append(dict(case=name,c_min=min(d["c"] for d in these),c_max=max(d["c"] for d in these),
                     mean_held_east=np.mean([r["east"] for r in these]),mean_gain_fixed=np.mean([r["gain_fixed"] for r in these]),
                     mean_gain_west=np.mean([r["gain_west"] for r in these]),n_better_fixed=sum(r["gain_fixed"]>0 for r in these)))
        if name=="main":
            primary=these;primary_curves=curves
            for y in range(2,5):
                tr=np.arange(y);r=fold(cube,tr,y);r.pop("index")
                chrono.append(dict(test_year=2000+y,trained_years=" ".join(str(2000+t) for t in tr),**r))
            for y,c in enumerate(curves):
                for j,v in enumerate(SPEEDS):
                    curve_rows.append(dict(year=2000+y,speed=v,east=c[0,j],west=c[1,j]))
    sim=simulate(axes(128,len(lon))[0])
    graph(out,primary_curves,primary,sim)
    save_csv(out/"folds.csv",rows);save_csv(out/"sensitivity.csv",sense);save_csv(out/"speed_curves.csv",curve_rows)
    save_csv(out/"chronological.csv",chrono);save_csv(out/"synthetic.csv",sim)
    save_csv(out/"advection.csv",ray_experiment())
    summary={"primary":sense[0],"chronological_gain_fixed":float(np.mean([r["gain_fixed"] for r in chrono])),
        "apparent_depth_min":min(r["h_apparent"] for r in primary),"apparent_depth_max":max(r["h_apparent"] for r in primary),
        "fixed_speed":FIXED,"mean_permutation_gain":float(np.mean([r["gain_permutation_median"] for r in primary]))}
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,default=HERE/"outputs")
    run(p.parse_args().out)
