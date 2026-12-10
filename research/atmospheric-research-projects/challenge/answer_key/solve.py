"""Reference implementation; all dependencies belong to Python's standard library."""
from math import exp,log
RD=287.05;EPS=RD/461.52
def excess(env_C,env_gkg,parcel_C,parcel_gkg):
    def tv(c,g):
        r=g/1000
        return (c+273.15)*(1+r/EPS)/(1+r)
    return tv(parcel_C,parcel_gkg)-tv(env_C,env_gkg)

def prepare(rows,requested_top,missing):
    if missing not in ("stop","dry"):raise ValueError("unknown moisture policy")
    pp=[r["p_hpa"] for r in rows]
    if not pp or not pp[0]>requested_top>=pp[-1] or any(a<=b for a,b in zip(pp,pp[1:])):
        raise ValueError("pressures must decrease and cover the requested top")
    pts=[]
    for row in rows:
        p,t,r,tp,rp=[row[k] for k in ("p_hpa","env_C","env_gkg","parcel_C","parcel_gkg")]
        if r is None and missing=="stop":break
        d=excess(t,0. if r is None else r,tp,rp)
        if p<requested_top:
            a,b=pts[-1]
            frac=log(a/requested_top)/log(a/p)
            pts.append((requested_top,b+(d-b)*frac));break
        pts.append((p,d))
        if p==requested_top:break
    if len(pts)<2:raise ValueError("fewer than two usable levels")
    return pts

def score(profile,lcl_hpa):
    if len(profile)<2 or any(p<=q or q<=0 for (p,d),(q,e) in zip(profile,profile[1:])):raise ValueError("bad column")
    ps=profile[0][0];grid=[(log(ps/p),d) for p,d in profile];xc=log(ps/lcl_hpa);pieces=[]
    for (a,u),(b,v) in zip(grid,grid[1:]):
        cuts=[a,b]
        if a<xc<b:cuts.append(xc)
        if u*v<0:cuts.append(a+(b-a)*(-u)/(v-u))
        cuts=sorted(set(cuts))
        for l,h in zip(cuts,cuts[1:]):
            mid=u+(v-u)*((h+l)/2-a)/(b-a)
            pieces.append((l,h,RD*(h-l)*mid))
    pos=[i for i,(a,b,w) in enumerate(pieces) if a>=xc-1e-12 and w>1e-10]
    ans=dict(top_hpa=profile[-1][0],lfc_hpa=None,el_hpa=None,cape=0.,cin=None,status="no_lfc")
    if not pos:return ans
    first,last=pos[0],pos[-1];open_top=last==len(pieces)-1 and profile[-1][1]>1e-10
    ans.update(lfc_hpa=ps*exp(-pieces[first][0]),el_hpa=None if open_top else ps*exp(-pieces[last][1]),
               cape=sum(pieces[i][2] for i in pos),cin=sum(min(0,w) for _,_,w in pieces[:first]),
               status="open_top" if open_top else "closed")
    return ans
