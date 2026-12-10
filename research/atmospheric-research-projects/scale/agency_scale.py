"""Compare Maysak agency positions; no atmospheric reconstruction is implied."""
import csv
from collections import Counter
from datetime import datetime,timedelta
from itertools import combinations
from math import sin,cos,sqrt,atan2,radians,floor
from pathlib import Path
from statistics import median
import hashlib,json

ROOT=Path(__file__).resolve().parent
AGENCIES=("USA","TOKYO","CMA","HKO","KMA")
TARGETS=("2020-09-01 00:00","2020-09-02 00:00","2020-09-03 00:00")
R=6371.0088

def distance(a,b):
    lat,lon=map(radians,a); p,q=map(radians,b)
    h=sin((p-lat)/2)**2+cos(p)*cos(lat)*sin((q-lon)/2)**2
    h=max(0.,min(1.,h))
    return 2*R*atan2(sqrt(h),sqrt(1-h))

def nearest_grid(location,spacing):
    """Return great-circle distance to nearest node on a regular geographic grid.
    All chosen spacings divide 90 and 360. Meridian and parallel origins are zero.
    """
    a,b=location;i=floor(a/spacing);j=floor(b/spacing)
    return min((distance(location,(p*spacing,q*spacing)),p*spacing,(q*spacing)%360)
               for p in (i,i+1) if -90<=p*spacing<=90 for q in (j,j+1))

def read():
    dat=ROOT/"ibtracs_maysak_source.tsv"
    rows=[]; current=None; prev=None
    with dat.open(encoding="utf-8",newline="") as f:
        for i,r in enumerate(csv.DictReader(f,delimiter="\t")):
            if int(r["source_line"])!=163+i or r["USA ATCF_ID"] not in ("WP102020",""):
                raise ValueError("Unexpected source row or ATCF storm ID")
            s=r["ISO_TIME_________"]
            if " " in s:
                current=s.split(" ")[0];ts=datetime.fromisoformat(s)
            else:
                if current is None: raise ValueError("Missing date at start")
                ts=datetime.fromisoformat(current+" "+s)
            if prev and ts-prev!=timedelta(hours=3): raise ValueError("Time discontinuity")
            prev=ts
            if len(r["IFLAG"])!=15:raise ValueError("Invalid flag")
            for n,agency in enumerate(AGENCIES):
                flag=r["IFLAG"][n]
                if flag not in "OIVP_": raise ValueError("Unexpected IFLAG")
                if flag not in "OIV":continue
                lat,lon=(r[agency+" "+k] for k in ("LAT","LON"))
                if not (lat and lon):raise ValueError("Original position missing")
                pres=r[agency+" PRES"] if flag in "OV" else ""
                rows.append({"utc":ts.strftime("%Y-%m-%d %H:%M"),"agency":agency,"flag":flag,
                    "lat":float(lat),"lon":float(lon),"pressure_hpa":float(pres) if pres else None,
                    "source_line":int(r["source_line"])})
    return rows

def write(name,rows):
    with (ROOT/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader()
        for r in rows:w.writerow({k:round(v,6) if isinstance(v,float) else v for k,v in r.items()})

def pos(r): return r["lat"],r["lon"]

def analyze(rows):
    pairs=[]; windows=[]; snaps=[]
    for utc in sorted(set(r["utc"] for r in rows)):
        group=[r for r in rows if r["utc"]==utc]
        if len(group)<2:continue
        dd=[]
        for a,b in combinations(group,2):
            d=distance(pos(a),pos(b));dd.append((d,a["agency"]+"-"+b["agency"]))
            pairs.append(dict(utc=utc,agency_a=a["agency"],agency_b=b["agency"],distance_km=d,
                pressure_a_minus_b_hpa=(a["pressure_hpa"]-b["pressure_hpa"] if
                a["pressure_hpa"] is not None and b["pressure_hpa"] is not None else None)))
        pressures=[r["pressure_hpa"] for r in group if r["pressure_hpa"] is not None]
        mid=median(d for d,_ in dd);big=max(d for d,_ in dd)
        # Define ties on unrounded values to within one metre.
        labels="/".join(label for d,label in dd if abs(d-big)<0.001)
        windows.append(dict(utc=utc,agencies=len(group),pairs=len(dd),median_pair_km=mid,
             diameter_km=big,farthest_pair=labels,n_pressure=len(pressures),
             min_pressure_hpa=min(pressures) if pressures else None,
             max_pressure_hpa=max(pressures) if pressures else None,
             pressure_span_hpa=(max(pressures)-min(pressures) if len(pressures)>=2 else None)))
        if utc in TARGETS:
            for a in group:
                for spacing in (0.25,0.5,1.,2.5,5.):
                    d,lat,lon=nearest_grid(pos(a),spacing)
                    snaps.append(dict(utc=utc,agency=a["agency"],spacing_deg=spacing,
                                      grid_lat=lat,grid_lon=lon,nearest_node_km=d))
    return pairs,windows,snaps

def cross_scores(rows, file):
    """Optional validation of the adjacent coarse-grid case's already fixed centers."""
    basetime=datetime(2020,9,1); scores=[]
    with file.open(encoding="utf-8",newline="") as f:
        for r in csv.DictReader(f):
            utc=(basetime+timedelta(hours=int(r["lead_h"]))).strftime("%Y-%m-%d %H:%M")
            if r["found"]!="1" or utc not in TARGETS: continue
            group=[a for a in rows if a["utc"]==utc]
            ds={a["agency"]:distance((float(r["lat"]),float(r["lon"])),pos(a)) for a in group}
            scores.append(dict(utc=utc,source=r["source"],criterion=r["criterion"],
                  lat=float(r["lat"]),lon=float(r["lon"]),n_agency=len(ds),min_km=min(ds.values()),
                  median_km=median(ds.values()),max_km=max(ds.values()),**{k+"_km":v for k,v in ds.items()}))
    return scores

def plot(rows,windows):
    from html import escape
    colors=dict(USA="#9156a4",TOKYO="#344962",CMA="#ab4a2e",HKO="#007d70",KMA="#bb7c12")
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="580" viewBox="0 0 1000 580" role="img"><title>美莎克五家机构的最佳路径位置差</title>',
         '<desc>三幅局地图显示相对东京中心的东向与北向位移。下图显示各个时次的位置直径。</desc>',
         '<rect width="1000" height="580" fill="#faf9f5"/><g font-family="Microsoft YaHei,Noto Sans CJK SC,sans-serif" fill="#21323c">']
    def text(x,y,s,size=13,anchor="start",color="#21323c"):
        out.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" text-anchor="{anchor}" fill="{color}">{escape(s)}</text>')
    def line(x,y,xx,yy,cl="#cdd6d2",w=1):
        out.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{xx:.2f}" y2="{yy:.2f}" stroke="{cl}" stroke-width="{w}"/>')
    text(50,36,"美莎克 ｜ 五家机构如何定位同一个中心",25)
    text(50,64,"上图为各机构相对东京中心的东、北位移（km），用外圈标识重合位置。三图比例相同。",14)
    for ix,t in enumerate(TARGETS):
        group=[a for a in rows if a["utc"]==t];base=next(a for a in group if a["agency"]=="TOKYO")
        x,y=180+323*ix,193;scl=2.45
        text(x,100,t[5:]+" UTC",15,"middle")
        for tick in (-30,-15,0,15,30):
            line(x+tick*scl,y-35*scl,x+tick*scl,y+35*scl)
            line(x-45*scl,y+tick*scl,x+45*scl,y+tick*scl)
            text(x+tick*scl,y+35*scl+14,str(tick),10,"middle")
            if ix==0:text(x-46*scl,y-tick*scl+3,str(tick),10,"end")
        overlaps=Counter(pos(a) for a in group)
        for a in group:
            dx=R*radians(a["lon"]-base["lon"])*cos(radians((a["lat"]+base["lat"])/2))
            dy=R*radians(a["lat"]-base["lat"])
            radius=2.5+2.8*(overlaps[pos(a)]-1);overlaps[pos(a)]-=1
            out.append(f'<circle cx="{x+dx*scl:.2f}" cy="{y-dy*scl:.2f}" r="{radius:.2f}" stroke="{colors[a["agency"]]}" stroke-width="2.3" fill="none"/>')
    for i,a in enumerate(AGENCIES):text(235+i*109,325,a,15,"middle",colors[a])
    text(52,360,"9 月 1–3 日 · 五机构同报时次的最大两两距离（km）",16)
    w=[r for r in windows if r["utc"][:10] in {t[:10] for t in TARGETS} and r["agencies"]==5]
    begin=datetime(2020,9,1);xx=lambda t:80+(datetime.fromisoformat(t)-begin).total_seconds()/3600*12
    maxd=max(60,max(a["diameter_km"] for a in w)); yy=lambda d:506-d/maxd*108
    for n in (0,20,40,60):
        line(80,yy(n),918,yy(n));text(68,yy(n)+4,str(n),12,"end")
    for a,b in zip(w,w[1:]):
        if datetime.fromisoformat(b["utc"])-datetime.fromisoformat(a["utc"])<=timedelta(hours=6):
            line(xx(a["utc"]),yy(a["diameter_km"]),xx(b["utc"]),yy(b["diameter_km"]),"#28697a",2)
    for a in w:
        out.append(f'<circle cx="{xx(a["utc"]):.2f}" cy="{yy(a["diameter_km"]):.2f}" r="4" fill="#28697a"/>')
    for day in (1,2,3):
        text(xx(f"2020-09-0{day} 00:00"),530,f"9 月 {day} 日 00 时",12,"middle")
    text(50,561,"各家分析可能采用相同的卫星或气象资料。机构间距离和气压范围均不代表真实误差的置信区间。",13)
    out.append("</g></svg>");(ROOT/"maysak_agencies.svg").write_text("\n".join(out)+"\n",encoding="utf-8")

def run():
    rows=read();pairs,windows,snaps=analyze(rows)
    for name,data in [("reported_positions.csv",rows),("pairwise.csv",pairs),("spread.csv",windows),
                      ("target_spread.csv",[w for w in windows if w["utc"] in TARGETS]),
                      ("nearest_regular_node.csv",snaps)]:
        write(name,data)
    option=ROOT.parent/"maysak"/"results"/"primary.csv"
    if option.is_file():
        scores=cross_scores(rows,option)
        if scores:write("coarse_centers_by_agency.csv",scores)
    plot(rows,windows)
    (ROOT/"provenance.json").write_text(json.dumps({
        "version":"IBTrACS v04r01","sid":"2020239N13134","accessed":"2026-12-10",
        "origin":"https://ncics.org/ibtracs/index.php?name=v04r01-2020239N13134",
        "format":"All available IBTrACS Data table, source lines 163–259, trimmed cells in source order; time-only cells inherit current day's date",
        "sha256":hashlib.sha256((ROOT/"ibtracs_maysak_source.tsv").read_bytes()).hexdigest(),
        "original_position_flags":["O","I","V"],"original_intensity_flags":["O","V"],
        "source_time_rows":97,"retained_positions":len(rows),"position_pairs":len(pairs),
        "target_utc":TARGETS,"earth_radius_km":R},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

if __name__=="__main__":run()
