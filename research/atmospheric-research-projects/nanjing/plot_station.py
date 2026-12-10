"""Small self-contained SVG figure, no plotting dependency."""
from html import escape

def make_plot(nj, hf, trends, path):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 690" width="960" height="690" role="img" aria-labelledby="title desc">',
         '<title id="title">南京站夏季热日、热夜和观测覆盖</title>',
         '<desc id="desc">上图为完整夏季的高温日与暖夜，下图为两个站分别满足质量要求的配对天数。图中标出南京迁站和数据来源变化。</desc>',
         '<rect width="960" height="690" fill="#faf9f5"/>',
         '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#23363a">']
    def label(x,y,t,size=14,color="#23363a",weight="normal",anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(t))}</text>')
    def line(x,y,X,Y,color,width=1,dash=""):
        svg.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{X:.2f}" y2="{Y:.2f}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>')
    def poly(pts,color,width,dash=""):
        p=" ".join(f"{x:.2f},{y:.2f}" for x,y in pts)
        svg.append(f'<polyline points="{p}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" stroke-dasharray="{dash}"/>')
    x0,x1=74,918
    X=lambda year:x0+(year-1951)/(2025-1951)*(x1-x0)
    label(x0,40,"南京的夏季热日和暖夜",27,weight="bold")
    label(x0,68,"GHCN-Daily 单站日值  ·  6–8 月  ·  1951–2025 年覆盖审查",15,color="#546665")
    label(x0,107,"A  完整夏季的越线天数",17,weight="bold")
    label(399,107,"日最高 ≥35°C",14,color="#ad431d")
    label(565,107,"日最低 ≥25°C",14,color="#11667b")
    label(731,107,"粗线为迁址前线性拟合",13,color="#647275")
    full=[r for r in nj if r["full_summer"]]
    ymax=((max(r[k] for r in full for k in ("hot_days","warm_nights"))+9)//10)*10
    Y=lambda v:350-v/ymax*202
    def phase(top,bottom):
        for yr,color in [(2007.5,"#9a795a"),(2012.5,"#7b7c8e")]:
            line(X(yr),top,X(yr),bottom,color,1,"3 4")
    for v in range(0,ymax+1,10):
        line(x0,Y(v),x1,Y(v),"#d7ddda"); label(x0-10,Y(v)+5,v,12,anchor="end")
    phase(142,350)
    for k,col in [("hot_days","#ad431d"),("warm_nights","#11667b")]:
        poly([(X(r["year"]),Y(r[k])) for r in full],col,1.6)
        a=next(a for a in trends if a["station"]=="Nanjing" and a["metric"]==k and
               a["start"]==1956 and a["end"]==2007 and a["block"]==5)
        rows=[r for r in full if 1956<=r["year"]<=2007]
        mid=sum(r[k] for r in rows)/len(rows)
        poly([(X(y),Y(mid+(y-1981.5)/10*a["ols"])) for y in (1956,2007)],col,3.8)
    label(X(2019),244,"覆盖不足",14,color="#7b7c8e",anchor="middle")
    label(X(2019),267,"不计算天数",13,color="#7b7c8e",anchor="middle")
    for y in (1951,1960,1970,1980,1990,2000,2010,2020,2025):
        label(X(y),372,y,12,anchor="middle")
    label(x0,419,"B  每年可用的成对日值",17,weight="bold")
    label(367,419,"南京",14,color="#11667b");label(473,419,"合肥（对照仅取 1956–2012 年）",14,color="#a4548a")
    Y2=lambda v:586-v/92*112
    for v in (0,46,92):
        line(x0,Y2(v),x1,Y2(v),"#d7ddda");label(x0-10,Y2(v)+5,v,12,anchor="end")
    phase(458,586)
    poly([(X(r["year"]),Y2(r["valid_pairs"])) for r in nj],"#11667b",3.3)
    poly([(X(r["year"]),Y2(r["valid_pairs"])) for r in hf],"#a4548a",2.0,"5 5")
    for y in (1951,1960,1970,1980,1990,2000,2010,2020,2025):
        label(X(y),608,y,12,anchor="middle")
    label(x0,650,"虚线标出 2008 年南京迁址、2013 年南京日值来源切换。完整夏季须有 92 天通过质控的成对记录。",14)
    svg.append("</g></svg>");path.write_text("\n".join(svg)+"\n",encoding="utf-8")
