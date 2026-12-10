"""Draw journal-style offline SVGs from measured numbers, no chart dependency."""
from pathlib import Path

HEAD='<svg xmlns="http://www.w3.org/2000/svg" role="img" viewBox="0 0 {w} {h}"><title>{title}</title><style>text{{font-family:Arial,Microsoft YaHei,sans-serif;fill:#273d3c}}.tick{{font-size:13px}}.sub{{font-size:14px;fill:#526b65}}.main{{font-size:23px;font-weight:600}}</style><rect width="100%" height="100%" fill="#fafbf8"/>'
COL={'climatology':'#6b7580','persistence':'#9c6628','damped':'#765599','sst':'#3376a1','sst_soi':'#007f68'}
LAB={'climatology':'历史月均','persistence':'持续性','damped':'季节阻尼','sst':'仅海温','sst_soi':'海温 + SOI'}
def txt(x,y,s,cls='tick',anchor='start'):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}">{s}</text>'
def color(v):
    # Diverging scale -1..+1, midpoint light.
    v=max(-1,min(1,v));lo=(167,66,30) if v<0 else (2,98,84);base=(250,248,236)
    return '#'+''.join(f'{round(a*(1-abs(v))+b*abs(v)):02x}' for a,b in zip(base,lo))
def draw(agg,monthly,out):
    out=Path(out)
    z=[HEAD.format(w=820,h=490,title='不同预报时效的 Niño-3.4 均方根误差'),txt(36,41,'提前几个月，海温还能预测多准？','main'),
       txt(36,71,'同一起报月逐期检验；误差越低越好。','sub')]
    import math
    top=math.ceil(max(r['rmse'] for r in agg)/.2)*.2
    left,right,up,down=82,773,142,392
    X=lambda v:left+(v-1)/11*(right-left)
    Y=lambda v:down-(down-up)*v/top
    for i in range(6):
        v=top*i/5; y=Y(v)
        z.extend([f'<path d="M{left} {y:.2f}H{right}" stroke="#d4ded9"/>',txt(left-10,y+4,f'{v:.2f}',anchor='end')])
    z.append(txt(left,126,'RMSE（°C）','sub'))
    for i in range(1,13):z.append(txt(X(i),down+23,str(i),anchor='middle'))
    z.append(txt((left+right)/2,down+53,'距最后已知海温的月数','sub','middle'))
    for i,k in enumerate(COL):
        x=40+151*i;col=COL[k]
        z.append(f'<line x1="{x}" x2="{x+23}" y1="98" y2="98" stroke="{col}" stroke-width="3"/>')
        z.append(txt(x+28,103,LAB[k]))
        a=sorted((r['lead'],r['rmse']) for r in agg if r['model']==k)
        pts=' '.join(f'{X(t):.2f},{Y(e):.2f}' for t,e in a)
        z.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.6"/>')
        z.extend(f'<circle cx="{X(t):.2f}" cy="{Y(e):.2f}" r="2.8" fill="{col}"/>' for t,e in a)
    z.append('</svg>');(out/'lead-skill.svg').write_text(''.join(z),encoding='utf-8')
    z=[HEAD.format(w=850,h=580,title='海温与 SOI 模型的起报月和提前月数相关系数图'),
       txt(32,40,'春季障碍出现在图里的什么位置？','main'),
       txt(32,69,'海温 + SOI 模型；每格是在相同起报月、相同时效下跨年份的预报与实况相关系数。','sub')]
    left,top,cw,ch=95,120,59,29
    z.append(txt(left,95,'纵向为起报月，横向为提前月数','sub'))
    for j in range(12):
        z.append(txt(left+(j+.5)*cw,top-6,str(j+1),anchor='middle'))
        z.append(txt(left-12,top+(j+.65)*ch,str(j+1)+' 月',anchor='end'))
    for r in monthly:
        if r['model']!='sst_soi':continue
        i,j=r['origin_month']-1,r['lead']-1; v=r['correlation']
        x,y=left+j*cw,top+i*ch
        z.append(f'<rect x="{x}" y="{y}" width="{cw-1}" height="{ch-1}" fill="{color(v)}"><title>起报 {i+1} 月；验证 {r["target_month"]} 月；r={v:.3f}；n={r["n"]}</title></rect>')
        z.append(f'<text x="{x+cw/2}" y="{y+19}" class="tick" text-anchor="middle" style="fill:{"white" if abs(v)>.6 else "#1b302e"}">{v:.2f}</text>')
    z.append(txt(34,512,'读法：1 月起报、提前 6 个月对应 7 月实况。小样本相关值可能波动。','sub'))
    z.append(txt(34,544,'色标','sub'))
    for i,v in enumerate([-1,-.5,0,.5,1]):
        x=88+i*91;z.append(f'<rect x="{x}" y="530" width="20" height="16" fill="{color(v)}" stroke="#adbcb4"/>')
        z.append(txt(x+25,544,f'{v:g}'))
    z.append('</svg>');(out/'seasonal-correlation.svg').write_text(''.join(z),encoding='utf-8')
