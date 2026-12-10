"""Offline vector figures, generated from CSV with Python's standard library."""
import csv, math
from pathlib import Path

ROOT=Path(__file__).resolve().parent/'results'
def read(n):
    with (ROOT/n).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def text(x,y,t,size=13,anchor='start',weight='normal',color='#18312c'):
    return f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{color}">{t}</text>'
def line(x,y,xx,yy,c='#dce3e0',width=1,dash=''):
    return f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{xx:.2f}" y2="{yy:.2f}" stroke="{c}" stroke-width="{width}" stroke-dasharray="{dash or "none"}"/>'
def path(coords,color,width=2.8,dash=''):
    raw=' '.join(f'{x:.2f},{y:.2f}' for x,y in coords)
    return f'<polyline points="{raw}" fill="none" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash or "none"}" stroke-linejoin="round"/>'
def dot(x,y,color,r=3):
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}"/>'
def start(w,h,title):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="{title}">',
            '<rect width="100%" height="100%" fill="white"/><g font-family="Arial,Microsoft YaHei,Noto Sans CJK SC,sans-serif" fill="#20382f">']
def save(name,a):(ROOT/name).write_text(''.join(a)+'</g></svg>',encoding='utf8')
def plots():
    s=[r for r in read('lead_summary.csv') if r['sample']=='each_lead']; w,h=740,347
    a=start(w,h,'西北太平洋热带气旋中心位置回报误差')
    metrics=[('clim','#938360','3 3','位置与季节'),('motion','#bf6337','6 3','匀速外推'),
             ('learned_motion','#667d98','9 2','仅用历史移速拟合'),('combined','#087562','','位置、季节和移速')]
    maxy=math.ceil(max(float(r[k+'_mean_km']) for r in s for k,*_ in metrics)/100)*100
    X=lambda L:67+(L-12)*620/60
    Y=lambda e:271-195*e/maxy
    a+=[text(45,28,'预报时效越长，运动外推的误差怎样变化？',19,weight='bold'),
        text(45,49,'2000–2022 年逐年回报　·　不同方法在每个时效使用相同的起报样本',12),
        text(45,68,'平均大圆距离误差（km）',12)]
    for g in range(0,maxy+1,100):
        a.extend([line(67,Y(g),690,Y(g)),text(59,Y(g)+4,str(g),11,'end')])
    for L in [12,24,48,72]:
        a.append(text(X(L),290,str(L),12,'middle'))
    a.append(text(377,309,'预报时效（小时）',12,'middle'))
    for j,(k,col,dash,name) in enumerate(metrics):
        coords=[(X(int(r['lead_h'])),Y(float(r[k+'_mean_km']))) for r in s]
        a.append(path(coords,col,2.8,dash))
        a.extend(dot(x,y,col) for x,y in coords)
        x=[42,198,342,529][j];a.extend([line(x,330,x+22,330,col,2.7,dash),text(x+26,334,name,12)])
    save('lead-error.svg',a)
    m=[r for r in read('maysak_forecasts.csv') if r['issue_utc']=='2020-09-01 00']
    tr=read('maysak_track.csv')
    stop=max(int(r['lead_h']) for r in m)
    from datetime import datetime,timedelta
    t0=datetime(2020,9,1); dates=[t0+timedelta(hours=i) for i in range(0,stop+1,6)]
    obs=[r for r in tr if datetime.strptime(r['utc'],'%Y-%m-%d %H') in dates]
    lons=[float(r['lon']) for r in obs]+[float(r[k+'_lon']) for r in m for k in ['motion','combined']]
    lats=[float(r['lat']) for r in obs]+[float(r[k+'_lat']) for r in m for k in ['motion','combined']]
    xmin=2*math.floor((min(lons)-0.5)/2);xmax=2*math.ceil((max(lons)+0.5)/2)
    ymin=2*math.floor((min(lats)-0.6)/2);ymax=2*math.ceil((max(lats)+0.6)/2)
    w,h=650,435
    # Local lon/lat chart with east distances adjusted at the mean latitude.
    factor=min(505/((xmax-xmin)*math.cos(math.radians((ymin+ymax)/2))),282/(ymax-ymin))
    ww=(xmax-xmin)*math.cos(math.radians((ymin+ymax)/2))*factor
    offset=(w-ww)/2; X=lambda d:offset+(d-xmin)*ww/(xmax-xmin);Y=lambda d:361-(d-ymin)*factor
    a=start(w,h,'2020 年美莎克中心轨迹与两种预报')
    a.extend([text(42,27,'美莎克：一次预报能否跟上台风转向？',19,weight='bold'),
              text(42,50,'起报 2020-09-01 00 UTC　·　点为对比时效，折线仅连接各时效的独立预报位置',12)])
    for d in range(xmin,xmax+1,2):
        a.extend([line(X(d),Y(ymin),X(d),Y(ymax)),text(X(d),Y(ymin)+16,str(d)+'°E',11,'middle')])
    for d in range(ymin,ymax+1,2):
        a.extend([line(X(xmin),Y(d),X(xmax),Y(d)),text(X(xmin)-8,Y(d)+4,str(d)+'°N',11,'end')])
    st=(X(float(m[0]['issue_lon'])),Y(float(m[0]['issue_lat'])))
    a.extend([path([(X(float(r['lon'])),Y(float(r['lat']))) for r in obs],'#273c56',3),
              *[dot(X(float(r['valid_lon'])),Y(float(r['valid_lat'])),'#273c56',3.5) for r in m]])
    for k,col,dash in [('motion','#bf6337','6 3'),('combined','#087562','')]:
        coords=[st]+[(X(float(r[k+'_lon'])),Y(float(r[k+'_lat']))) for r in m]
        a.append(path(coords,col,2.8,dash));a.extend(dot(x,y,col,3.5) for x,y in coords[1:])
    a.extend([dot(*st,'#273c56',4.5),text(st[0]-7,st[1]-6,'起报',11,'end')])
    for j,(col,dash,n) in enumerate([('#273c56','','JMA 回顾轨迹'),('#bf6337','6 3','匀速外推'),('#087562','','组合回归')]):
        x=[90,275,440][j];a.extend([line(x,405,x+25,405,col,2.6,dash),text(x+31,410,n,12)])
    save('maysak-track.svg',a)
if __name__=='__main__':plots()
