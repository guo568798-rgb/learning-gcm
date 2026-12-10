"""Make a dependency-free SVG forest plot and calendar of paired annual gains."""
import csv
from html import escape
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def main():
    def read(name):
        with (ROOT/"results"/name).open(encoding="utf-8") as f:
            return list(csv.DictReader(f))
    rows=[r for r in read("skill.csv") if r["setting"]=="common_expanding" and
          r["target"] in ("warm_nights","hot_days") and r["block_years"]=="4"]
    annual=read("paired_yearly_losses.csv")
    names={"nanjing":"南京","hefei":"合肥","warm_nights":"暖夜","hot_days":"高温日"}
    lbl=lambda r: names[r["station"]]+" · "+names[r["target"]]
    s=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 850 560" width="850" height="560" role="img" aria-labelledby="t d"><title id="t">前冬 Niño3.4 对两站夏季热事件的预测增益</title><desc id="d">上方显示趋势模型加入前冬海温后的 RMSE 改善及配对区组区间，下方是 1980 至 2007 年逐年误差绝对值的胜负。</desc>','<rect width="850" height="560" fill="#f7f8f3"/>','<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#23342e">']
    def txt(x,y,value,size=13,anchor="start",color="#23342e",bold=False):
        w="bold" if bold else "normal"
        s.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{color}" font-weight="{w}">{escape(str(value))}</text>')
    def line(x0,y0,x1,y1,color,width=1):
        s.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{color}" stroke-width="{width}"/>')
    txt(34,40,"前冬海温能改善当年夏季热事件预测吗？",24,bold=True)
    txt(34,69,"4 月 1 日起报 · 南京和合肥共同完整的 28 个夏季 · 1980–2007",14)
    txt(34,104,"A   平均预测误差改善（天）",16,bold=True)
    txt(34,128,"正值表示加入海温后 RMSE 下降。横线为 4 年配对区组的 95% 区间。")
    X=lambda z: 160+(z+2.3)/3.8*480
    for i in (-2,-1,0,1):
        x=X(i); line(x,148,x,278,"#84988d" if i==0 else "#d8ded4",1.5 if i==0 else 1)
        txt(x,298,str(i),12,"middle")
    for n,r in enumerate(rows):
        y=160+n*32; g=float(r["improvement_rmse_days"])
        a,b=map(float,(r["bootstrap_95_low"],r["bootstrap_95_high"]))
        col="#177c6a" if g>0 else "#9a5039"
        txt(34,y+5,lbl(r),14)
        line(X(a),y,X(b),y,col,2); line(X(a),y-4,X(a),y+4,col,2); line(X(b),y-4,X(b),y+4,col,2)
        s.append(f'<circle cx="{X(g):.1f}" cy="{y}" r="5" fill="{col}"/>')
        txt(650,y+5,f"{g:+.2f}  [{a:+.2f}, {b:+.2f}]",13)
    line(34,320,816,320,"#d8ded4")
    txt(34,352,"B   哪些年受益？",16,bold=True)
    txt(34,379,"每个格子是一个夏季。绿色为海温使绝对误差减小，棕色为绝对误差增大。")
    for n,r in enumerate(rows):
        q=[z for z in annual if z["target"]==r["target"] and z["station"]==r["station"]]
        y=394+n*26
        txt(34,y+15,lbl(r),13)
        for j,z in enumerate(q):
            val=float(z["reduction_in_squared_error_days2"])
            color="#308978" if val>0 else "#ba8069" if val<0 else "#afbbb0"
            s.append(f'<rect x="{150+23*j}" y="{y}" width="20" height="19" rx="2" fill="{color}"><title>{z["year"]}，平方误差改善 {val:+.2f} 天²</title></rect>')
    for yr in (1980,1985,1990,1995,2000,2007):
        txt(160+(yr-1980)*23,518,yr,12,"middle")
    txt(34,544,"观测来自 GHCN-Daily；海温为 NOAA PSL Niño3.4 月距平。台站资料与海温均为事后修订快照。",12)
    s.append("</g></svg>")
    (ROOT/"results"/"hindcast_skill.svg").write_text("\n".join(s)+"\n",encoding="utf-8")


if __name__=="__main__": main()
