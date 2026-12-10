"""Draw two accessible standalone SVGs without a plotting dependency."""
from html import escape
from verify import RESULTS, DATA, LEADS, read

INK='#142a3e';SUB='#425d70';BLUE='#116587';RED='#b54b3d';GRID='#d8e4e9'
def text(x,y,s,size=16,anchor='start',fill=INK,weight='normal'):
    return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{fill}">{escape(str(s))}</text>'
def line(x,y,xx,yy,color=GRID,width=1):
    return f'<path d="M{x},{y} L{xx},{yy}" stroke="{color}" stroke-width="{width}" fill="none"/>'
def dot(x,y,c,r=4):return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>'
def rectangle(x,y,w,h,fill):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" rx="3"/>'
def wrap(w,h,label,items):
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img"><title>{escape(label)}</title><rect width="100%" height="100%" fill="#ffffff"/><g font-family="Microsoft YaHei, PingFang SC, Noto Sans CJK SC, Arial, sans-serif">' + ''.join(items)+'</g></svg>'
def plot():
    sums=[r for r in read(RESULTS/'paired_summary.csv') if r['sample']=='each_lead' and r['method']=='combined']
    out=[text(39,36,'日本气象厅与统计组合模型的同场路径误差',26,weight='bold'),
         text(39,65,'2020 年西北太平洋  ·  每个点按同一风暴、同一起报时刻与同一时效配对',15,fill=SUB),
         text(39,113,'平均中心位置误差（km）',18,weight='bold'),text(579,113,'统计组合误差减去业务误差（km）',18,weight='bold')]
    x1={l:95+i*94 for i,l in enumerate(LEADS)};x2={l:641+i*94 for i,l in enumerate(LEADS)}
    y=lambda n:405-234*float(n)/1100
    for x in [x1,x2]:
        for tick in [0,250,500,750,1000]:
            out.extend([line(x[24]-12,y(tick),x[120]+12,y(tick)),text(x[24]-20,y(tick)+5,tick,13,'end',SUB)])
        for L in LEADS:out.append(text(x[L],430,f'{L} h',14,'middle',SUB))
    for field,color,label in [('jma_mean_km',BLUE,'JMA 业务'),('baseline_mean_km',RED,'统计组合')]:
        coords=[(x1[int(r['lead_h'])],y(r[field])) for r in sums]
        for p,pp in zip(coords,coords[1:]):out.append(line(*p,*pp,color,3))
        for (x,v),r in zip(coords,sums):
            out+=[dot(x,v,color),text(x,v-10,round(float(r[field])),13,'middle',color)]
    out.extend([dot(90,146,BLUE),text(103,151,'JMA 业务',14,fill=BLUE),dot(208,146,RED),text(222,151,'统计组合',14,fill=RED),
                text(592,152,'点为配对均值差，线为逐场台风重采样的 95% 区间',14,fill=SUB)])
    for r in sums:
        x=x2[int(r['lead_h'])]; lo=y(r['mean_gain_storm_boot95_lo_km']);hi=y(r['mean_gain_storm_boot95_hi_km'])
        out += [line(x,lo,x,hi,BLUE,2),line(x-6,lo,x+6,lo,BLUE,2),line(x-6,hi,x+6,hi,BLUE,2),dot(x,y(r['baseline_minus_jma_mean_km']),BLUE,5)]
    out += [text(40,477,'样本数随时效从 257 减至 34，风暴数从 22 减至 7。五个时效并非五份独立样本。',15,fill=SUB)]
    (RESULTS/'paired_skill.svg').write_text(wrap(1100,508,'年度配对路径误差与配对差值',out),encoding='utf8')
    by={(r['storm_id'],int(r['lead_h'])):r for r in read(RESULTS/'by_storm.csv') if r['method']=='combined'}
    storms=[(r['storm_id'],r['storm_name']) for r in read(DATA/'jma_table4_1.csv') if r['lead_h']=='24' and r['storm_id']!='ALL']
    out=[text(32,39,'哪些台风偏离了全年平均？',26,weight='bold'),
         text(32,68,'格内为统计组合减去 JMA 的逐场平均误差（km）；正值表示 JMA 的位置误差更小。',15,fill=SUB)]
    xs={L:252+100*i for i,L in enumerate(LEADS)}
    for L in LEADS:out.append(text(xs[L]+45,103,f'{L} h',16,'middle',weight='bold'))
    for i,(sid,name) in enumerate(storms):
        y0=117+27*i
        out.append(text(32,y0+18,f'{sid}   {name}',15,fill=INK))
        for L in LEADS:
            r=by.get((sid,L)); v=float(r['baseline_minus_jma_km']) if r else None
            color=('#edf1f3' if v is None else '#f0b6a6' if v<0 else '#dfeef0' if v<150 else '#b3d9de' if v<350 else '#6eb2bc' if v<650 else '#317d90')
            label='—' if v is None else f'{v:+.0f}'
            n=r['n'] if r else 0
            out.extend([f'<g><title>{name} {L} h, n={n}</title>',rectangle(xs[L],y0,90,23,color),
                        text(xs[L]+45,y0+17,label,14,'middle','#ffffff' if v is not None and v>=650 else INK),'</g>'])
    out.append(text(32,776,'灰格没有配对样本。Dolphin 的三个时效分别只有 9、5、1 例；逐格样本数见 by_storm.csv。',14,fill=SUB))
    (RESULTS/'storm_differences.svg').write_text(wrap(805,801,'各风暴和时效的配对误差差值',out),encoding='utf8')
if __name__=='__main__':plot()
