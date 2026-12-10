"""Show score/threshold, reference windows and actually confirmed alarm months."""
import csv
from stress import HERE,REF

def main():
    with (HERE/"results"/"monthly_scores.csv").open(encoding="utf-8") as f:
        q=[x for x in csv.DictReader(f) if x["partition"]=="test"]
    s=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 490" width="960" height="490" role="img" aria-labelledby="t"><title id="t">QBO 中断报警的真实命中与窗外误报</title><rect width="960" height="490" fill="#faf9f4"/><g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#253d3d">']
    def tx(x,y,v,n=12,b=False):
        s.append(f'<text x="{x}" y="{y}" font-size="{n}" font-weight="{700 if b else 400}">{v}</text>')
    def ln(x,y,a,b,c,w=1):
        s.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{a:.2f}" y2="{b:.2f}" stroke="{c}" stroke-width="{w}"/>')
    tx(32,38,"正常风型以外的异常，多久才会触发警报？",25,True)
    tx(32,65,"2015–2025 逐月监测。浅绿色为两段六个月参考窗；红点为已连续两个月超阈、当月真正发出的警报。",14)
    xx=lambda i:75+6.35*i
    for j,(name,title) in enumerate([("two_eof_shape","A  两项 EOF 以外的风型残差"),("monthly_climatology","B  相对同月气候廓线的距离")]):
        arr=[r for r in q if r["model"]==name];top=112+165*j;h=104;yy=lambda v:top+h-v/2.*h
        tx(32,top-12,title,15,True)
        for anchor,_ in REF:
            i=anchor-468;s.append(f'<rect x="{xx(i)-3.175:.2f}" y="{top}" width="{6*6.35:.2f}" height="{h}" fill="#d9eddd"/>')
        for k in [0,1,2]:
            ln(xx(0)-3,yy(k),xx(131)+3,yy(k),"#a07656" if k==1 else "#d4dfd5",1.5 if k==1 else 1)
            tx(53,yy(k)+4,k)
        pts=[(xx(i),yy(float(r["score"])/float(r["threshold"]))) for i,r in enumerate(arr)]
        s.append('<polyline points="'+' '.join(f'{a:.1f},{b:.1f}' for a,b in pts)+'" fill="none" stroke="#326c81" stroke-width="1.6"/>')
        for (a,b),r in zip(pts,arr):
            if r["alert"]=="1":s.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="3.2" fill="#ad523c"><title>{r["month"]} 报警</title></circle>')
        for i in range(0,132,24):tx(xx(i)-12,top+h+17,2015+i//12,11)
    tx(32,434,"纵轴是当月分数相对历史阈值的倍数，水平线 1 是阈值。参考窗按发表的起点加六个月固定。",13)
    tx(32,460,"两项 EOF 捕捉两次事件，同时有六段警报在参考窗之外开始。这里核查当月异常，不预测下一次中断。",13)
    s.append("</g></svg>")
    (HERE/"results"/"disruption_checks.svg").write_text("\n".join(s),encoding="utf-8")

if __name__=="__main__":main()
