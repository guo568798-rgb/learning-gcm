"""Generate a portable SVG from the saved out-of-sample diagnostics."""
import csv
from pathlib import Path
from html import escape

ROOT=Path(__file__).resolve().parent


def main():
    def rows(fn):
        with (ROOT/"results"/(fn+".csv")).open(encoding="utf-8") as f:
            return [r for r in csv.DictReader(f) if r["seasonal_basis"]=="quadratic"]
    yr=rows("by_summer"); rel=rows("reliability")
    s=['<svg xmlns="http://www.w3.org/2000/svg" width="890" height="480" viewBox="0 0 890 480" role="img" aria-labelledby="title desc"><title id="title">南京暖夜和十四日前的 MJO</title><desc id="desc">左图显示十四个夏季的 Brier 改善，右图显示目标周逐夜概率的可靠性。四个夏季改善，十个变差。</desc><rect width="890" height="480" fill="#f8f8f2"/><g fill="#273f41" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">']
    def txt(x,y,value,sz=12,align="start",bold=False):
        s.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{sz}" text-anchor="{align}" font-weight="{700 if bold else 400}">{escape(str(value))}</text>')
    def ln(x,y,xx,yy,color="#d4ddd7",w=1):
        s.append(f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{xx:.1f}" y2="{yy:.1f}" stroke="{color}" stroke-width="{w}"/>')
    txt(30,38,"在两周前加入 MJO，南京暖夜概率预报有改善吗？",24,bold=True)
    txt(30,65,"1994–2007 年逐夏验证 · 目标周 7 夜共用一个概率 · 14 个完整日历日不使用任何观测",14)
    txt(30,111,"A  每年加入 MJO 的 Brier 分数改善",16,bold=True)
    txt(475,111,"B  预报概率与实际暖夜频率",16,bold=True)
    X=lambda y:71+(y-1994)*26
    Y=lambda v:148+(.01-v)/.045*210
    for v in [-.03,-.02,-.01,0,.01]:
        ln(53,Y(v),425,Y(v),"#879d94" if v==0 else "#dde5dc")
        txt(47,Y(v)+4,f"{v:.2f}",11,"end")
    for r in yr:
        y=int(r["year"]);val=float(r["primary_bs_improvement"]);color="#3b8773" if val>0 else "#ac684d"
        s.append(f'<rect x="{X(y)-7:.1f}" y="{min(Y(0),Y(val)):.1f}" width="14" height="{abs(Y(val)-Y(0)):.1f}" fill="{color}"><title>{y} 年 {val:+.5f}</title></rect>')
    for y in [1994,1998,2002,2007]: txt(X(y),379,y,11,"middle")
    txt(32,410,"正值代表加入 MJO 后更准。14 个夏季中仅 4 个改善。",12)
    x0=550;y0=354;side=198
    xr=lambda p:x0+p*side; yy=lambda p:y0-p*side
    for i in (0.,.2,.4,.6,.8,1.):
        ln(xr(i),yy(0),xr(i),yy(1));ln(xr(0),yy(i),xr(1),yy(i))
        txt(xr(i),yy(0)+18,f"{i:.1f}",10,"middle");txt(xr(0)-7,yy(i)+3,f"{i:.1f}",10,"end")
    ln(xr(0),yy(0),xr(1),yy(1),"#9da69c",1.3)
    for m,col,marker in [("season_local","#35587d","circle"),("season_local_mjo","#b25e37","square")]:
        rr=[r for r in rel if r["model"]==m and int(r["nights"])>0]
        pts=[(xr(float(r["mean_probability"])),yy(float(r["observed_frequency"]))) for r in rr]
        s.append(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a,b in pts)}" fill="none" stroke="{col}" stroke-width="2"/>')
        for (a,b),r in zip(pts,rr):
            label=f'{r["nights"]} 夜，平均预报 {float(r["mean_probability"]):.3f}，实测 {float(r["observed_frequency"]):.3f}'
            q=f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4"' if marker=="circle" else f'<rect x="{a-3.5:.1f}" y="{b-3.5:.1f}" width="7" height="7"'
            tag="circle" if marker=="circle" else "rect"
            s.append(f'{q} fill="{col}"><title>{label}</title></{tag}>')
    txt(646,394,"平均预报概率",12,"middle");txt(498,141,"实测频率",11)
    txt(763,231,"●  当地对照",11);txt(763,252,"■  加入 MJO",11)
    txt(475,418,"每点为一个非空概率分组；0.8–1.0 区间没有样本。",12)
    ln(30,437,858,437)
    txt(30,463,"对照含目标周日序、年份和相同截止日的当地近期暖夜比例。数据来自 GHCN-Daily 和澳大利亚气象局。",12)
    s.append("</g></svg>")
    (ROOT/"results"/"skill_reliability.svg").write_text("\n".join(s)+"\n",encoding="utf-8")


if __name__=="__main__": main()
