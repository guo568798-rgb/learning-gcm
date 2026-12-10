"""Plot published error and retention for alternative verification samples."""
from pathlib import Path
import csv
ROOT=Path(__file__).resolve().parent
def read(f):return list(csv.DictReader((ROOT/f).open(encoding='utf-8')))
def tx(x,y,s,sz=14,col='#243741',anchor='start',w=400):
    return f'<text x="{x}" y="{y}" fill="{col}" font-size="{sz}" font-weight="{w}" text-anchor="{anchor}">{s}</text>'
def ln(x,y,xx,yy,col,width=1):
    return f'<line x1="{x}" y1="{y}" x2="{xx}" y2="{yy}" stroke="{col}" stroke-width="{width}"/>'
def point(x,y,color):
    return f'<circle cx="{x:.1f}" cy="{y}" r="5.4" fill="{color}" stroke="white" stroke-width="1"/>'
def plot():
    sel={r['regime']:r for r in read('selection.csv') if r['lead_h']=='48'}
    ex={(r['regime'],r['sample']):r for r in read('extended_verification.csv')}
    a=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 450" role="img" aria-labelledby="rt rd" style="font-family:Microsoft YaHei,Noto Sans CJK SC,Arial,sans-serif"><title id="rt">涵盖温带化后位置对台风路径误差检验的影响</title><desc id="rd">按起报时纬度、运动方向分组，比较持续热带样本与增加温带阶段后样本的保留比例及48小时平均位置误差。</desc><rect width="900" height="450" fill="#fff"/>',
       tx(30,42,"允许验证温带化后的中心位置，会改变哪组成绩？",24,w=700),
       tx(30,69,"西北太平洋 · JMA 最佳路径 · 2000–2022 · 48 小时回报",14,'#50616a'),
       tx(159,121,"起报样本可检验比例",16,w=700),tx(488,121,"联合统计模型中心位置平均误差",16,w=700)]
    c1='#11766f';c2='#b4562e'
    X=lambda x:165+245*x/100;Y=lambda x:500+295*x/1000;y0=152;h=30
    for v in (0,25,50,75,100):
        a.extend([ln(X(v),y0-8,X(v),y0+5*h+8,'#e1e6e8'),tx(X(v),y0+5*h+29,f'{v}%',12,'#4f626b','middle')])
    for v in (0,250,500,750,1000):
        a.extend([ln(Y(v),y0-8,Y(v),y0+5*h+8,'#e1e6e8'),tx(Y(v),y0+5*h+29,f'{v}',12,'#4f626b','middle')])
    a.append(tx(812,y0+5*h+29,'km',12,'#4f626b'))
    names={'L_W':'较低纬 · 向西','L_M':'较低纬 · 弱东西分量','L_E':'较低纬 · 向东','H_W':'较高纬 · 向西','H_M':'较高纬 · 弱东西分量','H_E':'较高纬 · 向东'}
    for j,(g,n) in enumerate(names.items()):
        y=y0+j*h;a.append(tx(147,y+4,n,14,anchor='end'))
        v=sel[g];p=float(v['retained_pct']);p2=100*int(ex[g,'expanded']['n_origins'])/int(v['all_issue_eligible'])
        e=float(ex[g,'tropical']['combined_mean_km']);e2=float(ex[g,'expanded']['combined_mean_km'])
        for f,s,t in ((X,p,p2),(Y,e,e2)):
            a.extend([ln(f(s),y-2,f(t),y+2,'#8d9ca4',2.3),point(f(s),y-2,c1),point(f(t),y+2,c2)])
    a.extend([point(160,369,c1),tx(172,374,"连续为热带阶段",14),point(317,369,c2),tx(329,374,"同时允许仍有轨迹的温带阶段",14),
              tx(30,416,"分组仅用起报时位置和过去 12 小时移动。纬度分界为 25°N，东西分量阈值为 ±2 km/h。",14,'#556972'),'</svg>'])
    (ROOT/'selection.svg').write_text(''.join(a),encoding='utf-8')
if __name__=='__main__':plot()
