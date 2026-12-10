from math import log
from html import escape
def draw(profs,rows,file):
    s=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 948 568" width="948" height="568" role="img"><title>南京与诺曼两次探空的虚温差廓线</title>',
       '<desc>在对数气压坐标下分别画地面气块和最低一百百帕混合层气块相对环境的虚温，零线区分正、负浮力。</desc>',
       '<rect width="948" height="568" fill="#faf9f5"/><g font-family="Microsoft YaHei,Noto Sans CJK SC,sans-serif" fill="#253b40">']
    def text(x,y,v,size=13,anchor="start",col='#253b40'):
        s.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{col}">{escape(str(v))}</text>')
    def line(x,y,X,Y,col,width=1):
        s.append(f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{X:.1f}" y2="{Y:.1f}" stroke="{col}" stroke-width="{width}"/>')
    text(34,39,"沿着探空抬升，一团空气在哪些高度比环境轻？",23)
    text(34,68,"横轴为气块减环境的虚温差（K）。零线右侧有正浮力；纵轴按对数气压排列。",14)
    text(250,98,"地面气块",15,col="#ae4d29");text(383,98,"最低 100 hPa 混合层气块",15,col="#096e78")
    for n,(name,title) in enumerate([("Nanjing","南京 · 2014-07-11 12 UTC"),("Norman","诺曼 · 2011-05-22 12 UTC")]):
        x0=87+452*n;x1=x0+360;top,bot=161,478
        curves=[profs[name,d] for d in (0,100)]
        lo=min(min(pr[:,3]) for pr in curves);hi=max(max(pr[:,3]) for pr in curves)
        # Same scale both panels to compare excess temperatures and cap depth.
        lo=min(-16,min(min(profs[key][:,3]) for key in profs if key[1] in (0,100)))
        hi=max(12,max(max(profs[key][:,3]) for key in profs if key[1] in (0,100)))
        X=lambda v:x0+(v-lo)/(hi-lo)*(x1-x0)
        Y=lambda p:bot-log(1000/p)/log(10)*(bot-top)
        text(x0,139,title,17)
        for p in (1000,850,700,500,300,200,100):
            line(x0,Y(p),x1,Y(p),"#d8dfdc");text(x0-7,Y(p)+4,p,12,"end")
        for v in (-15,-10,-5,0,5,10):
            line(X(v),top,X(v),bot,"#657d7c" if v==0 else "#e2e7e3",1.7 if v==0 else 1)
            text(X(v),501,v,12,"middle")
        for curve,col in zip(curves,("#ae4d29","#096e78")):
            q=curve[::3].tolist()+[curve[-1].tolist()]
            points=" ".join(f"{X(d):.2f},{Y(p):.2f}" for p,te,tp,d,h in q)
            s.append(f'<polyline points="{points}" stroke="{col}" stroke-width="2.15" fill="none"/>')
    text(34,544,"仅表示两个固定观测剖面的气块浮力。南京在缺露点的上层取干端假设，饱和端敏感性另见数据表。",14)
    s.append("</g></svg>");file.write_text("\n".join(s)+"\n",encoding="utf-8")
