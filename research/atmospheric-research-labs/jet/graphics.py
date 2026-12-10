"""Small dependency-free SVG plots with embedded scientific image arrays."""
from math import log10,ceil
from html import escape

BG="#fbfaf6"; INK="#213532";GRID="#cad5cf"
COL=["#667a88","#776a99","#ae601b","#087664","#b4493d"]
CJK="Microsoft YaHei, Noto Sans CJK SC, sans-serif"

def begin(w,h,title):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img"><title>{escape(title)}</title><rect width="100%" height="100%" fill="{BG}"/><g font-family="{CJK}" fill="{INK}">', txt(30,36,title,22,bold=True)]

def txt(x,y,text,size=13,anchor="start",bold=False,color=INK):
    return f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" font-size="{size}" fill="{color}" font-weight="{"700" if bold else "400"}">{escape(str(text))}</text>'

def line(xa,ya,xb,yb,c=GRID,dash="",wt=1):
    return f'<line x1="{xa}" y1="{ya}" x2="{xb}" y2="{yb}" stroke="{c}" stroke-width="{wt}" stroke-dasharray="{dash or "none"}"/>'

def axes(bits,left,top,w,h,xrange,yrange,xt,yt,xlabel,ylabel,ylog=False):
    x0,x1=xrange;y0,y1=yrange
    if ylog: y0,y1=log10(y0),log10(y1)
    X=lambda x:left+(x-x0)/(x1-x0)*w
    Y=lambda y:top+(1-((log10(y) if ylog else y)-y0)/(y1-y0))*h
    for x in xt:
        bits.append(line(X(x),top,X(x),top+h));bits.append(txt(X(x),top+h+20,f"{x:g}",12,"middle"))
    for y in yt:
        bits.append(line(left,Y(y),left+w,Y(y))); bits.append(txt(left-9,Y(y)+4,f"{y:g}",12,"end"))
    bits.extend([line(left,top+h,left+w,top+h,INK),line(left,top,left,top+h,INK),txt(left+w/2,top+h+44,xlabel,14,"middle"),txt(left,top-12,ylabel,13)])
    return X,Y

def series(bits,X,Y,pairs,color,dash="",width=2.5):
    pts=" ".join(f"{X(x):.1f},{Y(y):.1f}" for x,y in pairs)
    bits.append(f'<polyline points="{pts}" stroke="{color}" stroke-width="{width}" fill="none" stroke-linejoin="round" stroke-dasharray="{dash or "none"}"/>')

def finish(path,bits):
    path.write_text("".join(bits)+"</g></svg>",encoding="utf-8")

def plot_dispersion(out,sweep,base):
    b=begin(820,465,"哪些波长可以增长？")
    b.append(txt(30,61,"两层纬向风之差 ΔU 为 12 至 32 m/s；曲线为无纬向侧壁、经向波数为零的连续谱。",13))
    X,Y=axes(b,68,132,710,238,(2500,13000),(0,.75),[3000,5000,7000,9000,11000,13000],[0,.15,.3,.45,.6,.75],"东西方向波长（km）","振幅指数增长率（天⁻¹）")
    for i,s in enumerate((12,16,20,24,32)):
        x=48+143*i
        b.extend([line(x,87,x+25,87,COL[i],wt=3),txt(x+31,92,f"ΔU = {s}",12)])
        series(b,X,Y,[(r["wavelength_km"],r["growth_per_day"]) for r in sweep if r["shear_m_s"]==s],COL[i])
    x,y=X(base["lambda_opt_km"]),Y(base["growth_per_day"])
    b.extend([f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{COL[3]}"/>',txt(32,446,"灰色零线与坐标轴重合，表示 12 m/s 时没有正的模态增长率。圆点标记 24 m/s 的峰值。",13)])
    finish(out/"dispersion.svg",b)

def plot_evolution(out,rr):
    b=begin(820,660,"当扰动变大，线性理论还能预测多久？")
    b.append(txt(30,61,"同一组初始扰动；有非线性的模式采用 96 × 48 网格。下图跟踪新生成波数获得的能量。",13))
    for x,c,label,d in [(80,"#087664","完整非线性方程",""),(310,"#af512e","相同初态的线性演化","7 4")]:
        b.extend([line(x,88,x+33,88,c,d,3),txt(x+40,93,label,13)])
    vals=[r[k] for r in rr for k in ("energy_m2_s2","linear_energy_m2_s2")]
    low=10**int(__import__("math").floor(log10(min(vals))))
    hi=10**int(ceil(log10(max(vals))))
    yt=[10**i for i in range(int(round(log10(low))),int(round(log10(hi)))+1)]
    X,Y=axes(b,70,138,708,170,(0,14),(low,hi),range(0,15,2),yt,"积分时间（天）","扰动能量（m²/s²，对数刻度）",True)
    series(b,X,Y,[(r["day"],r["energy_m2_s2"]) for r in rr],"#087664")
    series(b,X,Y,[(r["day"],r["linear_energy_m2_s2"]) for r in rr],"#af512e","7 4")
    X,Y=axes(b,70,415,708,143,(0,14),(0,100),range(0,15,2),[0,25,50,75,100],"积分时间（天）","初态未含波数的能量占比（%）")
    series(b,X,Y,[(r["day"],100*r["new_mode_energy_fraction"]) for r in rr],"#79679b")
    b.append(txt(30,636,"固定背景垂直切变持续供能。图中能量由两层动能和可用位能组成，定义见项目说明。",13))
    finish(out/"nonlinear.svg",b)

def field_panel(out,items):
    b=begin(840,565,"上层位涡扰动的空间演变")
    b.append(txt(30,64,"东西方向长 24,000 km，南北方向长 12,000 km。各图的蓝色为负、红色为正，白色为零。",14))
    for i,(day,cap,png) in enumerate(items):
        x=30+399*(i%2);y=103+211*(i//2)
        b.extend([txt(x,y-9,f"第 {day:g} 天　色标范围 ±{cap:.2f} × 10⁻⁵ s⁻¹",13,bold=True),
                  f'<image x="{x}" y="{y}" width="374" height="187" xlink:href="data:image/png;base64,{png}"/>'])
    b.append(txt(30,541,"各面板按本时刻的最大绝对值定标，适合比较形状。振幅变化请看配套能量曲线。",13))
    finish(out/"upper_pv.svg",b)
