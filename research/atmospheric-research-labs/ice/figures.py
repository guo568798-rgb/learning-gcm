"""Make accessible, standalone SVG figures from the CSV files (stdlib only)."""
from pathlib import Path
import csv
from html import escape

HERE=Path(__file__).resolve().parent; R=HERE/"results"
INK="#182b38";MUT="#506572";BLUE="#116a8b";RED="#b04830";GREEN="#187460"
def load(filename):
    with (R/filename).open(encoding="utf-8",newline="") as f:return list(csv.DictReader(f))

def text(x,y,v,size=13,color=INK,anchor="start",weight="normal"):
    return f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{escape(str(v))}</text>'
def line(x1,y1,x2,y2,color,width=1,dash=""):
    return f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash or "none"}" />'
def dot(x,y,color,r=3.5):
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}" stroke="white" stroke-width="1"/>'
def path(points,color,w=2.5,dash=""):
    p=" ".join(f"{x:.2f},{y:.2f}" for x,y in points)
    return f'<polyline points="{p}" fill="none" stroke="{color}" stroke-width="{w}" stroke-linejoin="round" stroke-dasharray="{dash or "none"}"/>'
def frame(bits,box,xr,yr,xt,yt,xlabel,ylabel,cid):
    x,y,w,h=box;x0,x1=xr;y0,y1=yr
    X=lambda a:x+w*(a-x0)/(x1-x0)
    Y=lambda a:y+h-h*(a-y0)/(y1-y0)
    bits.append(f'<defs><clipPath id="{cid}"><rect x="{x}" y="{y}" width="{w}" height="{h}"/></clipPath></defs>')
    bits.append(text(x,y-12,ylabel,12,MUT))
    for yy in yt:
        bits.extend([line(x,Y(yy),x+w,Y(yy),"#d9e2e6"),text(x-9,Y(yy)+4,f"{yy:g}",12,MUT,"end")])
    for xx in xt:
        bits.extend([line(X(xx),y+h,X(xx),y+h+4,MUT),text(X(xx),y+h+19,f"{xx:g}",12,MUT,"middle")])
    bits.append(text(x+w/2,y+h+46,xlabel,13,MUT,"middle"));return X,Y
def svg(w,h,title,description,bits):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-labelledby="ttl desc" style="font-family:Microsoft YaHei,Noto Sans CJK SC,Arial,sans-serif"><title id="ttl">{escape(title)}</title><desc id="desc">{escape(description)}</desc><rect width="{w}" height="{h}" fill="#fdfefd"/>'+''.join(bits)+'</svg>'
def draw():
    branch=load("branches.csv"); folds=load("folds.csv"); ram=load("ramp_rates.csv")
    bits=[text(32,37,"一颗行星的四个转折点",26,INK,weight="bold"),
          text(32,63,"沿连续平衡解追踪太阳辐照与平均温度。实线能稳定停留，虚线受到微小扰动后会离开。",15,MUT)]
    def panel(box,xr,yr,xt,yt,title,cid):
        x,y,w,h=box
        bits.append(text(x,y-39,title,16,INK,weight="bold"))
        X,Y=frame(bits,box,xr,yr,xt,yt,"太阳常数 S₀（W/m²）","半球平均温度（°C）",cid)
        bits.append(f'<g clip-path="url(#{cid})">')
        # Unite segments by status below to preserve the dash pattern.
        groups=[]; pts=[]; last=None
        for a in branch:
            ok=int(a["stable"])==1;pt=(X(float(a["solar_wm2"])),Y(float(a["mean_T_c"])))
            if ok!=last and pts:
                groups.append((last,pts+[pt]));pts=[]
            pts.append(pt);last=ok
        groups.append((last,pts))
        for status,p in groups:
            bits.append(path(p,BLUE if status else RED,2.6,"" if status else "5 4"))
        for f in folds:
            bits.append(dot(X(float(f["solar_wm2"])),Y(float(f["mean_T_c"])),INK,4))
        bits.append("</g>")
    panel((75,153,420,247),(1110,1790),(-54,38),[1150,1300,1450,1600,1750],[-50,-30,-10,10,30],
          "整条平衡曲线","all")
    panel((596,153,300,247),(1325,1337),(6,14),[1326,1329,1332,1335],[6,8,10,12,14],
          "放大暖态附近的小冰盖转折","zoom")
    bits.extend([line(76,473,106,473,BLUE,3),text(115,478,"稳定平衡",14),line(228,473,257,473,RED,3,"5 4"),
                 text(266,478,"线性不稳定平衡",14),dot(440,473,INK),text(451,478,"平衡折点",14),
                 text(75,510,"黑点左侧或右侧的响应取决于气候历史；高温段的小回转与整颗行星进入雪球态是两次不同的转变。",13,MUT)])
    (HERE/"bifurcation.svg").write_text(svg(950,535,"冰反照率反馈的平衡分支","稳定与不稳定解以及暖态附近小冰盖折点的局部放大。",bits),encoding="utf-8")
    sens=load("sensitivity.csv")
    bits=[text(32,37,"反馈强度与试验速度分别改变什么？",25,INK,weight="bold"),
          text(32,63,"左图改变冰的反照率。右图保持物理参数不变，改变太阳常数升降的速度。",15,MUT)]
    X,Y=frame(bits,(76,139,375,225),(.545,.695),(1050,2200),[.55,.62,.69],[1100,1400,1700,2000],"冰反照率","平衡阈值 S₀（W/m²）","alb")
    for field,col,label in (("freeze_wm2",BLUE,"进入雪球"),("melt_wm2",RED,"离开雪球")):
        a=[r for r in sens if float(r["D_wm2K"])==.6]
        p=[(X(float(r["alpha_ice"])),Y(float(r[field]))) for r in a]
        bits.append(path(p,col))
        for x,y in p:bits.append(dot(x,y,col,4.5))
    rsel=[r for r in ram if float(r["dt_years"])==.05]
    ymax=max(abs(float(r["signed_offset_wm2"])) for r in rsel)
    ytop=(int(ymax)//5+1)*5
    X,Y=frame(bits,(553,139,338,225),(0,2.1),(0,ytop),[.1,.5,1,1.5,2],list(range(0,ytop+1,5 if ytop<=35 else 10)),"|dS₀/dt|（W/m²/年）","超过平衡阈值的绝对幅度（W/m²）","ramp")
    for label,col in (("freeze",BLUE),("melt",RED)):
        p=[(X(float(r["rate_abs_wm2_per_year"])),Y(abs(float(r["signed_offset_wm2"])))) for r in rsel if r["event"]==label]
        bits.append(path(p,col))
        for x,y in p:bits.append(dot(x,y,col,4.5))
    bits.extend([line(76,445,106,445,BLUE,3),text(115,450,"进入雪球",14),line(228,445,257,445,RED,3),text(266,450,"离开雪球",14),
                 text(75,483,"左图固定 D=0.60。右图以平均温度穿越 −15°C 作为转变事件，时间步长为 0.05 年。",13,MUT)])
    (HERE/"sensitivity.svg").write_text(svg(950,515,"反照率与有限速率试验","分别展示两类太阳常数平衡阈值及其动态越界幅度。",bits),encoding="utf-8")
if __name__=="__main__":
    draw()
