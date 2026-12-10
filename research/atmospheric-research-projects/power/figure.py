"""Draw conditional power at the planned effect sizes from saved simulation results."""
import csv
from design import ROOT
def main():
    with (ROOT/"results"/"power.csv").open() as f:r=list(csv.DictReader(f))
    s=['<svg xmlns="http://www.w3.org/2000/svg" width="790" height="395" viewBox="0 0 790 395" role="img"><title>给定改善水平下的条件检出概率</title><rect width="790" height="395" fill="#f8f8f3"/><g font-family="Microsoft YaHei, sans-serif" fill="#273d3e">']
    def txt(x,y,v,n=12):s.append(f'<text x="{x}" y="{y}" font-size="{n}">{v}</text>')
    x=lambda v:70+316*v;y=lambda p:315-210*p
    txt(25,36,"若真实增益只有半天，检出概率有多高？",24);txt(25,63,"假设南京历史配对误差的波动延续，四年区组、单侧 5% 检验。点是实际模拟，线段仅连接情景。",13)
    for p in (0,.2,.4,.6,.8,1):
        s.append(f'<path d="M70 {y(p)} H705" stroke="#c5d0cb"/>');txt(29,y(p)+4,f"{p:.0%}")
    for q in (0,.25,.5,1.,2.):txt(x(q)-8,339,f"{q:g}")
    for n,col in [(20,"#bc734f"),(30,"#337e76"),(50,"#395786")]:
        pts=[(float(a["true_rmse_gain_days"]),float(a["estimated_detection_probability"])) for a in r if a["summers"]==str(n) and a["block_years"]=="4"]
        s.append('<polyline points="'+' '.join(f'{x(a):.1f},{y(b):.1f}' for a,b in pts)+f'" fill="none" stroke="{col}" stroke-width="2.5"/>')
        for a,b in pts:s.append(f'<circle cx="{x(a):.2f}" cy="{y(b):.2f}" r="3" fill="{col}"/>')
        i=(20,30,50).index(n);s.append(f'<rect x="{180+i*155}" y="81" width="17" height="4" fill="{col}"/>');txt(203+i*155,87,f"{n} 个夏季")
    txt(240,370,"预设的 RMSE 绝对改善（天）",14);s.append("</g></svg>")
    (ROOT/"results"/"power.svg").write_text("\n".join(s),encoding="utf-8")
if __name__=="__main__":main()
