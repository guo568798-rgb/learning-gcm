"""Render one standalone SVG from the archived independent calculations."""
from pathlib import Path
import csv

ROOT=Path(__file__).resolve().parent
def read(name):
    with (ROOT/name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))
def text(x,y,s,size=15,anchor="start",color="#203b42",weight="normal"):
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{color}" font-weight="{weight}">{s}</text>'
def ln(x,y,xx,yy,color="#dbe4e3",width=1,dash=""):
    return f'<line x1="{x}" y1="{y}" x2="{xx}" y2="{yy}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash or "none"}"/>'
def main():
    prof=read("latitude_profiles.csv"); roots=read("five_equilibria.csv"); pulse=read("pulse_thresholds.csv")
    colors=["#205ea2","#778b94","#09826d","#b45d26","#613899"]
    o=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 745" role="img" aria-label="固定太阳辐照下的五种平衡纬度温度剖面，以及三种冷却方式触发冰封需要的全球平均降温幅度"><rect width="840" height="745" fill="#fcfdfb"/><g font-family="Microsoft YaHei,Noto Sans CJK SC,Arial,sans-serif">']
    o.append(text(44,44,"相同的太阳，截然不同的地表温度",26,weight="bold"))
    o.append(text(44,76,"固定太阳常数 1,330 W/m²。实线表示稳定平衡，虚线表示在对称扰动下不稳定的平衡。",15))
    xl,xr,yt,yb=83,605,105,348
    X=lambda l:xl+(xr-xl)*l/90
    Y=lambda t:yb-(t+65)*(yb-yt)/95
    for tc in (-60,-40,-20,0,20):
        o.append(ln(xl,Y(tc),xr,Y(tc)));o.append(text(xl-9,Y(tc)+4,str(tc),13,"end"))
    for la in (0,15,30,45,60,75,90):
        o.append(ln(X(la),yb,X(la),yb+5));o.append(text(X(la),yb+19,str(la),13,"middle"))
    o.extend([ln(xl,yb,xr,yb,"#40616c"),ln(xl,yt,xl,yb,"#40616c"),text(xl,yt-6,"地表温度 / °C",13),text((xl+xr)/2,yb+43,"纬度 / °N",14,"middle"),text(625,132,"各状态全球均温",14,weight="bold")])
    for i,r in enumerate(roots):
        s=[p for p in prof if int(p['state_id'])==i+1]
        points=" ".join(f"{X(float(p['latitude_deg'])):.2f},{Y(float(p['T_C'])):.2f}" for p in s)
        stable=r["stable_symmetric"]=="True"; dash="none" if stable else "6 5"
        o.append(f'<polyline fill="none" stroke="{colors[i]}" stroke-width="2.3" stroke-dasharray="{dash}" points="{points}"/>')
        yy=164+i*30
        o.extend([ln(625,yy-4,652,yy-4,colors[i],2.5,dash),text(661,yy,f"{float(r['mean_C']):+.2f} °C",14)])
    o.extend([ln(45,410,795,410),text(44,454,"同量热量，从哪个纬度移走？",24,weight="bold"),text(44,482,"固定太阳常数 1,310 W/m²。从相同的稳定部分冰封态出发，一次性冷却后恢复原方程。",15)])
    records={r["profile"]:r for r in pulse if float(r["solar_W_m2"])==1310 and int(r["modes"])==40 and float(r["dt_years"])==.05}
    for i,(k,label) in enumerate([("equator_weighted","赤道加强"),("uniform","各纬度均匀"),("pole_weighted","极地加强")]):
        val=(float(records[k]["largest_tested_return_K"])+float(records[k]["smallest_tested_freeze_K"]))/2
        y=525+i*49; w=val/22*500
        o.append(text(145,y+2,label,15,"end"));o.append(f'<rect x="160" y="{y-14}" width="{w:.2f}" height="19" fill="#167c78"/>');o.append(text(171+w,y+2,f"{val:.2f} K",15,weight="bold"))
    for val in (0,5,10,15,20):
        x=160+val/22*500
        o.extend([ln(x,637,x,642,"#597078"),text(x,660,str(val),12,"middle")])
    o.extend([ln(160,637,160+500,637,"#597078"),text(410,690,"触发雪球所需的全球平均瞬时降温 / K",15,"middle"),text(44,724,"柱长取分类区间中点。三种扰动的面积平均形状因子均为 1，阈值只适用于本模型与指定初态。",13,color="#455e64"),'</g></svg>'])
    (ROOT/"equilibria_and_cooling.svg").write_text("\n".join(o)+"\n",encoding="utf-8")
if __name__=="__main__": main()
