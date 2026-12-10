from html import escape
def plot(rows,file):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="936" height="617" viewBox="0 0 936 617" role="img"><title>理想低压在不同格距和压力梯度下的检出率</title>',
         '<desc>四幅热图，横轴为格距，纵轴为涡旋半宽，注释是随机相位中通过一百帕邻格门槛的百分比。</desc>',
         '<rect width="936" height="617" fill="#fbfaf6"/>',
         '<g font-family="Microsoft YaHei,Noto Sans CJK SC,sans-serif">']
    def tx(x,y,s,size=13,anch="start",color="#223638",bold=False):
        w="bold" if bold else "normal"
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anch}" fill="{color}" font-weight="{w}">{escape(s)}</text>')
    tx(36,43,"同一个低压，几成格点相位能通过 1 hPa 检测门槛？",25,bold=True)
    tx(36,73,"格中数字为检出率。行给出压差减半的半径，列给出假设格距；颜色越深，检出率越高。",15)
    for ii,(tilt,mode,label) in enumerate([(0.,"point","A  ·  无背景梯度，点采样"),(0.,"area","B  ·  无背景梯度，格平均"),(.6,"point","C  ·  背景压力向东增加，点采样"),(.6,"area","D  ·  背景压力向东增加，格平均")]):
        X=130+(ii%2)*452;Y=152+(ii//2)*213
        tx(X-88,Y-43,label,17,bold=True)
        for j,d in enumerate((.5,2.5,5.625)):tx(X+44+j*88,Y-9,f"{d:g}°",13,"middle")
        for i,h in enumerate((60.,150.,300.)):
            tx(X-12,Y+25+i*38,f"{h:.0f} km",13,"end")
            for j,d in enumerate((.5,2.5,5.625)):
                row=next(r for r in rows if r["tilt_hpa_per_100km"]==tilt and r["mode"]==mode and
                         r["half_width_km"]==h and r["grid_deg"]==d and r["cut_hpa"]==1.)
                v=row["detected_frac"];col=[round(a+(b-a)*v) for a,b in zip((239,241,232),(15,94,107))]
                xx=X+j*88;yy=Y+i*38
                svg.append(f'<rect x="{xx}" y="{yy}" width="86" height="36" fill="rgb({col[0]},{col[1]},{col[2]})"/>')
                tx(xx+43,yy+24,f"{100*v:.1f}%",15,"middle","#fff" if v>.57 else "#173638",True)
    tx(36,544,"背景梯度为每 100 km 上升 0.6 hPa。中心压差 45 hPa。无背景时的“真中心”为解析低压核中心。",14)
    tx(36,572,"在格点贴近两个同深邻格的相位，严格八邻规则很容易失败。检出率与压力场是否存在是两件事。",14)
    tx(36,601,"理想化试验  ·  结果不代表任何一次真实台风的实况或预报",12,color="#536765")
    svg.append("</g></svg>");file.write_text("\n".join(svg)+"\n",encoding="utf-8")
