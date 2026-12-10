import csv,sys,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent))
from audit import Project
from track import distance,p_reduced,write_table

def lows(field,lat):
    rise=np.minimum.reduce([np.roll(np.roll(field,a,axis=0),b,axis=1)-field for a in (-1,0,1) for b in (-1,0,1) if (a,b)!=(0,0)])
    ok=(np.abs(lat)>=10)&(np.abs(lat)<=65);ok[[0,-1]]=False
    return list(zip(*np.where(ok[:,None] & (rise>=1.))))

def matching(graph):
    right={}
    def visit(i,seen):
        for j in graph[i]:
            if j in seen:continue
            seen.add(j)
            if j not in right or visit(right[j],seen):right[j]=i;return True
        return False
    for i in range(len(graph)):visit(i,set())
    return right
def meet(ref,vals,lat,lon,rad):
    g=[]
    for i,j in ref:
        d=[float(distance(lat[i],lon[j],lat[u],lon[v])) for u,v in vals]
        g.append([v for v in np.argsort(d) if d[v]<=rad])
    return len(matching(g))

def main():
    days=[];geo=[];total=[]
    with np.load(HERE/"fields.npz") as a:
        lat,lon,phi,land=a["lat"],a["lon"],a["phi"],a["land"]
        proj=Project(lat,lon,21);p_phi=proj(phi)
        for case in ("winter2020","summer2020","typhoon2020"):
            for idx,sp in enumerate(a[case]):
                raw=p_reduced(sp,phi,290.);ref=lows(raw,lat)
                for tag,z in [("project_fields_then_reduce",p_reduced(proj(sp),p_phi,290.)),("reduce_then_project",proj(raw))]:
                    pred=lows(z,lat);exact=len(set(ref)&set(pred));paired=meet(ref,pred,lat,lon,750.)
                    days.append(dict(case=case,lead_h=int(a[case+"_lead"][idx]),path=tag,n_reference=len(ref),n_evaluated=len(pred),n_exact=exact,
                        n_within750=paired,n_ref_unmatched=len(ref)-paired,n_evaluated_unmatched=len(pred)-paired))
                    for i,j in ref:
                        category="ocean" if land[i,j]<.1 else ("land" if land[i,j]>.9 else "mixed")
                        geo.append(dict(case=case,lead_h=int(a[case+"_lead"][idx]),path=tag,category=category,lat=lat[i],lon=lon[j],exact=int((i,j) in pred)))
    for case in ("winter2020","summer2020","typhoon2020","two_holdouts"):
        for kind in ("project_fields_then_reduce","reduce_then_project"):
            rows=[r for r in days if (r["case"]==case or (case=="two_holdouts" and r["case"]!="typhoon2020")) and r["path"]==kind]
            k={v:sum(r[v] for r in rows) for v in ("n_reference","n_evaluated","n_exact","n_within750","n_ref_unmatched","n_evaluated_unmatched")}
            total.append(dict(case=case,path=kind,days=len(rows),**k,exact_recall=k["n_exact"]/k["n_reference"],
                         near_recall=k["n_within750"]/k["n_reference"],near_precision=k["n_within750"]/k["n_evaluated"]))
    write_table(HERE/"daily.csv",days);write_table(HERE/"by_place.csv",geo);write_table(HERE/"summary.csv",total)
    for r in total:print(r["case"],r["path"],r["n_reference"],r["n_evaluated"],r["n_exact"],r["n_within750"])
if __name__=="__main__":main()
