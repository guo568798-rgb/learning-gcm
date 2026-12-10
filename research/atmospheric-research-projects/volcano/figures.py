"""Render the event timeline and counterfactual diagnostics as stand-alone SVG."""
import csv
import json
from html import escape
from study import OUT


def text(x,y,s,sz=14,c="#213641",anc="start",bold=False):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-family="Arial,sans-serif" font-size="{sz}" fill="{c}" text-anchor="{anc}" font-weight="{700 if bold else 400}">{escape(str(s))}</text>'


def line(x1,y1,x2,y2,c="#d9e2e4",w=1,dash=""):
    return f'<line x1="{x1:.2f}" x2="{x2:.2f}" y1="{y1:.2f}" y2="{y2:.2f}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash}"/>'


def rect(x,y,w,h,fill):
    return f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill}"/>'


def dot(x,y,r,c):
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{c}"/>'


def series(pts,c,w=2):
    a=" ".join(f"{x:.2f},{y:.2f}" for x,y in pts)
    return f'<polyline points="{a}" fill="none" stroke="{c}" stroke-width="{w}" stroke-linejoin="round" stroke-linecap="round"/>'


def save(name,b,h=730,w=1000):
    t=f'<svg xmlns="http://www.w3.org/2000/svg" role="img" viewBox="0 0 {w} {h}"><title>{name}</title><rect width="100%" height="100%" fill="#ffffff"/>'
    (OUT/(name+".svg")).write_text(t+''.join(b)+'</svg>\n',encoding="utf-8")


def records(file):
    with (OUT/file).open(encoding="utf-8") as f:return list(csv.DictReader(f))


def event():
    data=[r for r in records("monthly.csv") if -24<=int(r["relative_month"])<=36]
    layer=[r for r in records("satellite_profiles.csv") if -24<=int(r["relative_month"])<=36]
    b=[text(36,38,"Pinatubo: aerosol loading and delayed cooling",26,bold=True),
       text(36,65,"Monthly observations, June 1989 – June 1994  |  eruption month = 0",15)]
    x=lambda i:90+(i+24)/60*840
    green="#177f76";blue="#265793";orange="#b45b24";lite="#eaf4ef"
    def axis(top,height,lo,hi,ticks):
        y=lambda v:top+height-(v-lo)/(hi-lo)*height
        b.append(rect(x(5.5),top,x(17.5)-x(5.5),height,lite))
        for v in ticks:
            b.extend([line(x(-24),y(v),x(36),y(v)),text(x(-24)-8,y(v)+4,f"{v:g}",12,anc="end")])
        b.append(line(x(0),top,x(0),top+height,"#4a5c65",1.3,"4 3"))
        return y
    b.append(text(36,110,"A  |  Global stratospheric optical depth at 550 nm",16,bold=True))
    y=axis(125,125,0,.18,[0,.05,.10,.15])
    b.append(series([(x(int(r["relative_month"])),y(float(r["AOD_550_global"]))) for r in data],green,2.6))
    b.append(dot(x(8),y(.1494),4,green));b.append(text(x(8)+11,y(.1494)-6,"Feb 1992  ·  0.1494",13,green))
    b.append(text(36,287,"B  |  Global surface residual, relative to the pre-eruption mean (°C)",16,bold=True))
    vv=[float(r["residual_minus_pre_degC"]) for r in data]
    import math
    ymin=min(-.5,math.floor(min(vv)*10)/10); ymax=max(.4,math.ceil(max(vv)*10)/10)
    y=axis(301,132,ymin,ymax,[-.4,-.2,0,.2,.4])
    for field,color,width in (("residual_minus_pre_degC","#a9b7c5",1.3),("five_month_residual_minus_pre_degC",blue,2.6)):
        b.append(series([(x(int(r["relative_month"])),y(float(r[field]))) for r in data],color,width))
    b.append(dot(x(15),y(-.4353215),4,blue));b.append(text(x(15)+12,y(-.4353215)+3,"Sep 1992  ·  five-month trough",13,blue))
    b.append(text(36,477,"C  |  Satellite layer anomalies, same tropical belt (20°S–20°N)",16,bold=True))
    b.append(text(36,498,"Five-month smoothed residuals from separate background fits, relative to the pre-eruption mean (°C)",12))
    fields=("TLS_20S_20N_smoothed_residual","TLT_20S_20N_smoothed_residual")
    vals=[float(r[k]) for r in layer for k in fields]
    y=axis(512,113,min(-.5,math.floor(min(vals)*2)/2),max(1.5,math.ceil(max(vals)*2)/2),[-.5,0,.5,1,1.5])
    for field,col in zip(fields,(orange,blue)):
        b.append(series([(x(int(r["relative_month"])),y(float(r[field]))) for r in layer],col,2.5))
    for i in (-24,-18,-12,-6,0,6,12,18,24,30,36):b.append(text(x(i),646,f"{i:+d}" if i else "0",12,anc="middle"))
    b.append(text(510,667,"Months from June 1991",13,anc="middle"))
    b.extend([line(81,695,106,695,orange,2.6),text(112,700,"Lower stratosphere",12),line(285,695,310,695,blue,2.6),text(316,700,"Lower troposphere",12),
              rect(505,687,22,12,lite),text(534,700,"Primary response window (+6 to +17)",12)])
    save("pinatubo-timeline",b,725)


def comparisons():
    s=json.loads((OUT/"summary.json").read_text()); p=records("placebo_junes.csv");layers=records("satellite_layer_comparison.csv")
    b=[text(32,38,"Two checks on the cooling signal",25,bold=True),text(32,65,"Identical outcome window: December 1991 – November 1992 minus June 1989 – May 1991.",14)]
    b.extend([text(32,110,"A  |  Event contrast versus low-aerosol pseudo-events",16,bold=True),
              text(32,133,"Each grey dot is a different June, with its window held out of the background fit.",13)])
    x=lambda v:140+(v+.35)/.55*760
    for a in [-.3,-.2,-.1,0,.1,.2]:
        b.extend([line(x(a),156,x(a),239),text(x(a),260,f"{a:+.1f}",12,anc="middle")])
    for i,r in enumerate(sorted(p,key=lambda t:float(t["residual_contrast_degC"]))):
        b.append(dot(x(float(r["residual_contrast_degC"])),193+(i%3-1)*9,4.5,"#728992"))
    e=s["residual_contrast_degC"]
    b.extend([dot(x(e),193,7,"#ad512b"),text(x(e),169,"Pinatubo",13,"#ad512b",anc="middle",bold=True),text(510,283,"Adjusted surface temperature contrast (°C)",13,anc="middle")])
    b.append(text(32,331,"B  |  Observed and adjusted contrasts across atmospheric layers",16,bold=True))
    b.append(text(32,354,"All regressions in panel B use the common satellite-era calendar. Spatial footprints differ outside the tropics.",13))
    xx=lambda v:270+(v+.6)/1.8*630
    for a in [-.5,0,.5,1]:
        b.extend([line(xx(a),375,xx(a),563,"#84969b" if a==0 else "#d9e2e4",1.2),text(xx(a),585,f"{a:+.1f}",12,anc="middle")])
    names=["Surface, global","Lower troposphere, broad belt","Lower troposphere, tropics","Lower stratosphere, broad belt","Lower stratosphere, tropics"]
    for i,(r,n) in enumerate(zip(layers,names)):
        yy=390+40*i;v=float(r["raw_change_degC"]);u=float(r["adjusted_change_degC"])
        b.extend([text(32,yy+4,n,13),line(xx(v),yy,xx(u),yy,"#adc2bc",2.5),dot(xx(v),yy,4.5,"#707d83"),dot(xx(u),yy,5.2,"#117f74")])
    b.extend([text(570,612,"Temperature contrast (°C)",13,anc="middle"),dot(105,640,4.5,"#707d83"),text(117,645,"Observed",13),dot(246,640,5,"#117f74"),text(258,645,"Trend + month + lagged ENSO adjusted",13)])
    save("placebos-and-layers",b,672)


if __name__=="__main__":event();comparisons()
