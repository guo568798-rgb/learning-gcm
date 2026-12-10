"""Rebuild two vector illustrations using the supplied numerical results."""
import csv, gzip, math
from html import escape
from pathlib import Path
from cones import HERE,OUT,LEADS


def label(x,y,s,size=14,color="#203340",anchor="start",bold=False):
    return f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}" font-family="Arial, sans-serif" font-size="{size}" text-anchor="{anchor}" font-weight="{700 if bold else 400}">{escape(str(s))}</text>'


def line(x1,y1,x2,y2,color="#d4dce0",width=1,dash=""):
    return f'<line x1="{x1:.2f}" x2="{x2:.2f}" y1="{y1:.2f}" y2="{y2:.2f}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>'


def dot(x,y,r,color):
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}"/>'


def write_svg(name,w,h,b,title):
    s=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img"><title>{escape(title)}</title><rect width="100%" height="100%" fill="#fff"/>'
    (OUT/name).write_text(s+''.join(b)+'</svg>\n',encoding="utf-8")


def table(name):
    with (OUT/name).open(encoding="utf-8",newline="") as f:return list(csv.DictReader(f))


def performance():
    rs=table("summary.csv"); ss=[r for r in table("subgroups.csv") if r["lead_h"]=="12"]
    colors=("#667788","#137977"); b=[label(28,34,"Calibration of tropical cyclone centre-error radii",24,bold=True),
        label(28,62,"Western North Pacific   |   rolling five-season calibration   |   held-out 2010–2022",15)]
    b+=[label(30,116,"All eligible origins",18,bold=True),label(30,138,"95% whole-storm intervals",13),label(536,116,"Issue-time motion, 12 h lead",18,bold=True),label(536,138,"Observed group coverage",13)]
    def axis(lo,hi,x0,x1,ymax,ticks):
        xx=lambda x: x0+(x-lo)/(hi-lo)*(x1-x0)
        for x in ticks:b.extend([line(xx(x),164,xx(x),ymax),label(xx(x),ymax+23,f"{x:.0%}",12,anchor="middle")])
        b.append(line(xx(2/3),157,xx(2/3),ymax,"#bd6a24",1.6,"5 4"))
        return xx
    x=axis(.60,.72,114,480,373,[.60,.63,.66,.69,.72])
    for i,r in enumerate(rs):
        yy=188+i*49
        b.append(label(31,yy+4,r['lead_h']+" h",15,bold=True))
        for j,k in enumerate(("uniform_cover","conditional_cover")):
            y=yy-5+j*11; co=colors[j]
            b+=[line(x(float(r[k+"_lo"])),y,x(float(r[k+"_hi"])),y,co,2),dot(x(float(r[k])),y,4,co)]
    x=axis(.30,.80,710,990,373,[.3,.4,.5,.6,.7,.8])
    for i,r in enumerate(ss):
        yy=185+i*41
        b.append(label(535,yy+4,r['group'].replace('_',' ')+"  ("+r['n']+")",13))
        for j,k in enumerate(("uniform_cover","conditional_cover")):
            b.append(dot(x(float(r[k])),yy-3+j*7,4,colors[j]))
    b.extend([dot(34,438,5,colors[0]),label(46,443,"Uniform by lead",14),dot(215,438,5,colors[1]),label(227,443,"Motion-conditioned",14),
              line(439,438,475,438,"#bd6a24",1.6,"5 4"),label(483,443,"2/3 target",14)])
    b.append(label(30,484,"Fast-turning and unresolved cases use the uniform radius if calibration history is sparse or motion is unresolved.",13))
    write_svg("calibration.svg",1020,510,b,"Held-out coverage and coverage within motion groups")


def bearing_point(lat,lon,br,d):
    p,q,b,a=math.radians(lat),math.radians(lon),math.radians(br),d/6371.0088
    p2=math.asin(math.sin(p)*math.cos(a)+math.cos(p)*math.sin(a)*math.cos(b))
    q2=q+math.atan2(math.sin(b)*math.sin(a)*math.cos(p),math.cos(a)-math.sin(p)*math.sin(p2))
    return math.degrees(p2),math.degrees(q2)


def project(a,b,c,d):
    p,q=map(math.radians,(a,c));dl=math.radians(d-b)
    e=math.cos(q)*math.sin(dl);n=math.cos(p)*math.sin(q)-math.sin(p)*math.cos(q)*math.cos(dl)
    h=math.hypot(e,n); ang=math.atan2(h,math.sin(p)*math.sin(q)+math.cos(p)*math.cos(q)*math.cos(dl))
    return (0,0) if h<1e-15 else (6371.0088*ang*e/h,6371.0088*ang*n/h)


def example():
    data=HERE/"data/hindcasts.csv.gz"
    with gzip.open(data,"rt") as f:rs={int(r["lead_h"]):r for r in csv.DictReader(f) if r["storm_id"]=="2009" and r["issue_utc"]=="2020-08-30 00"}
    with gzip.open(OUT/"test_cases.csv.gz","rt") as f:cs={int(r["lead_h"]):r for r in csv.DictReader(f) if r["storm_id"]=="2009" and r["issue_utc"]=="2020-08-30T00"}
    p0,b0=float(rs[12]["lat0"]),float(rs[12]["lon0"])
    b=[label(28,34,"When all four lead-specific circles miss",24,bold=True),
       label(28,62,"Maysak   |   30 August 2020 00 UTC   |   statistical hindcast",15)]
    colors=["#9ac6bf","#69b6a8","#279584","#136f67"]
    circles=[];points=[];truth=[];domain=[]
    for i,l in enumerate(LEADS):
        r=rs[l];p,q=float(r["forecast_lat"]),float(r["forecast_lon"]);rad=float(cs[l]["conditional_radius_km"])
        circle=[project(p0,b0,*bearing_point(p,q,j,rad)) for j in range(0,361,2)]
        circles.append(circle);points.append(project(p0,b0,p,q));truth.append(project(p0,b0,float(r["verify_lat"]),float(r["verify_lon"])))
        domain+=circle+[points[-1],truth[-1],(0,0)]
    imin=min(q[0] for q in domain);imax=max(q[0] for q in domain);jmin=min(q[1] for q in domain);jmax=max(q[1] for q in domain)
    scale=min(520/(imax-imin),380/(jmax-jmin))
    def tr(v):return 36+(v[0]-imin)*scale,475-(v[1]-jmin)*scale
    def ply(vs,color,width=1,fill="none",op=1.,dash=""):
        coords=" ".join(f"{x:.1f},{y:.1f}" for x,y in map(tr,vs))
        return f'<polyline points="{coords}" stroke="{color}" stroke-width="{width}" fill="{fill}" fill-opacity="{op}" stroke-dasharray="{dash}"/>'
    for i in reversed(range(4)): b.append(ply(circles[i],colors[i],1.3,colors[i],.10))
    b.append(ply([(0,0),*points],"#116f68",2));b.append(ply([(0,0),*truth],"#bb5729",2.3,dash="5 3"))
    for i,pt in enumerate(points):b.append(dot(*tr(pt),3.1,"#116f68"))
    for i,pt in enumerate(truth):b.append(dot(*tr(pt),4,"#bb5729"));b.append(label(tr(pt)[0]+7,tr(pt)[1]-4,str(LEADS[i])+" h",12,color="#9f4018"))
    ox,oy=tr((0,0));b+= [dot(ox,oy,4,"#263e4d"),label(ox+7,oy+17,"Issue",12)]
    b+= [label(599,125,"Lead",13,bold=True),label(673,125,"Radius",13,bold=True),label(762,125,"Error",13,bold=True)]
    for i,l in enumerate(LEADS):
        b+= [label(600,163+i*43,f"{l} h",15,bold=True),label(670,163+i*43,f'{float(cs[l]["conditional_radius_km"]):.0f} km',15),
             label(764,163+i*43,f'{float(cs[l]["error_km"]):.0f} km',15)]
    b+= [line(600,365,625,365,"#116f68",2),label(633,370,"Forecast centre",14),line(600,398,625,398,"#bb5729",2,"5 3"),label(633,403,"Verified centre",14)]
    b+= [line(40,508,40+250*scale,508,"#394853",2.5),label(40,528,"250 km",12),
          label(152,527,"Local azimuthal equidistant projection centred at the issue fix. North is up.",12)]
    write_svg("maysak-circles.svg",890,555,b,"Maysak forecast circles and subsequent observed centres")


if __name__=="__main__":
    performance();example()
