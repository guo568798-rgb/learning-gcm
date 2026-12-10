"""Draw an exact wind time–pressure section and interactive month inspector, offline."""
from pathlib import Path
import csv,json,math
from html import escape
import numpy as np
from study import ROOT,PRESS,read,stamp

def main():
    w,_,rows=read();out=ROOT/"results"
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="580" viewBox="0 0 1000 580" role="img" aria-labelledby="a"><title id="a">新加坡平流层风随月份和气压的演变</title><rect width="1000" height="580" fill="#faf9f5"/><g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#213239">']
    def text(x,y,s,size=12,anchor="start",b="normal"):svg.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" text-anchor="{anchor}" font-weight="{b}">{escape(str(s))}</text>')
    def rgb(v):
        base=np.array([247,246,238]);end=np.array([180,63,40] if v<0 else [28,111,142])
        c=base+(end-base)*min(abs(v)/32.,1.);return "#%02x%02x%02x"%tuple(int(a) for a in c)
    text(30,37,"新加坡上空的风向如何逐层转换？",24,b="bold")
    text(30,64,"每格为一个探空月平均值。暖色为东风（负），冷色为西风（正）。层与层之间没有观测插值。",14)
    xs=82;nx=862
    def section(start,end,top,height,ticks):
        n=end-start;dx=nx/n
        lp=np.log(np.array(list(PRESS[::-1]),float));edge=np.r_[lp[0]-(lp[1]-lp[0])/2,(lp[1:]+lp[:-1])/2,lp[-1]+(lp[-1]-lp[-2])/2]
        py=lambda z:top+height*(z-edge[0])/(edge[-1]-edge[0]);yy=[py(z) for z in edge]
        for j,p in enumerate(PRESS[::-1]):
            text(xs-10,py(lp[j])+4,p,11,"end")
            for i in range(start,end):
                v=w[i,PRESS.index(p)]
                svg.append(f'<rect x="{xs+(i-start)*dx:.2f}" y="{yy[j]:.2f}" width="{dx+.03:.2f}" height="{yy[j+1]-yy[j]+.02:.2f}" fill="{rgb(v)}"/>')
        for t in ticks:
            xx=xs+nx*(t-start)/(end-start)
            text(xx,top+height+17,stamp(t)[:4],11,"middle")
    text(30,102,"A  全部 600 个月",16,b="bold");text(30,124,"hPa",12)
    section(0,600,117,170,[12*(y-1976) for y in (1976,1980,1990,2000,2010,2020,2025)])
    text(30,345,"B  2013–2024 年放大：正常下传之外也有中断",16,b="bold");text(30,370,"hPa",12)
    section(444,588,363,126,[12*(y-1976) for y in (2013,2015,2017,2019,2021,2023)])
    for i,v in enumerate([-30,-20,-10,0,10,20,30]):
        x=270+i*63;svg.append(f'<rect x="{x}" y="526" width="63" height="10" fill="{rgb(v)}"/>')
        text(x+31,552,f"{v:+d}" if v else "0",11,"middle")
    text(737,539,"东西向风（m/s）",12)
    text(30,574,"KIT / FU Berlin 热带探空月平均风，资料版本 v33。纵轴按气压的对数排列。",11)
    svg.append("</g></svg>");(out/"time_pressure.svg").write_text("\n".join(svg),encoding="utf-8")
    args=json.dumps(np.round(w,1).tolist(),separators=(",",":"))
    page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>新加坡 QBO 逐月查验</title><style>body{font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif;background:#f9f9f3;color:#213239;max-width:980px;margin:auto;padding:20px}h1{font-size:clamp(22px,4vw,32px)}canvas{width:100%;height:auto;display:block;border:1px solid #d6dfdd}label{display:block;margin:10px 0}select,input{font:inherit}input{width:min(75%,600px);vertical-align:middle}table{border-collapse:collapse}td,th{padding:3px 11px;border-bottom:1px solid #d6dfdd;text-align:right}.data{overflow:auto}</style>
<h1>把一段东风或西风，从 10 hPa 追踪到 70 hPa</h1><p>正值为西风，蓝色；负值为东风，橙红色。先选一段有明显倾斜色带的年代，移动月份，对照下方七个实测层的风速。图中白色竖线标出选中月份，背景为实际月平均。</p>
<label>显示区间 <select id="range"><option value="0,600">1976–2025</option><option value="0,120">1976–1985</option><option value="120,240">1986–1995</option><option value="240,360">1996–2005</option><option value="360,480">2006–2015</option><option value="444,588">2013–2024（扰动时期）</option></select></label>
<canvas id="c" width="1000" height="260" aria-label="七层月平均风的时压剖面"></canvas><label>月份 <input id="t" type="range" min="0" max="599" value="480"> <b id="m"></b></label>
<div class="data"><table><tr id="head"></tr><tr id="data"></tr></table></div>
<p>试着记录一个清晰周期中 30 hPa 和 50 hPa 转西风的月份，再看东风。全记录的主要统计要求连续三个月风速超过同向 2 m/s。选中单月的符号变化未必构成一个新位相。移动滑块只用于了解资料，研究结论来自全时段一致的判据。</p>
<small>来源：KIT / FU Berlin，Zenodo v33；1976–1989 年新加坡巴耶利峇、之后为樟宜。各灰度相同的零风附近无明确方向，静态完整报告见同目录 README。</small>
<script>const w=ARRAY,p=[70,50,40,30,20,15,10],$=id=>document.getElementById(id),ctx=$('c').getContext('2d');
function color(v){const a=[247,246,238],b=v<0?[180,63,40]:[28,111,142];return 'rgb('+a.map((z,i)=>Math.round(z+(b[i]-z)*Math.min(Math.abs(v)/32,1))).join(',')+')'}
function month(t){return (1976+Math.floor(t/12))+'-'+String(1+t%12).padStart(2,'0')}
function draw(){const [a,b]=$('range').value.split(',').map(Number),t=+$('t').value;ctx.fillStyle='#f9f9f3';ctx.fillRect(0,0,1000,260);const X=i=>60+920*(i-a)/(b-a),height=220,levels=p.slice().reverse().map(Math.log),edges=[levels[0]-(levels[1]-levels[0])/2,...levels.slice(1).map((x,i)=>(x+levels[i])/2),levels[6]+(levels[6]-levels[5])/2],Y=x=>8+height*(x-edges[0])/(edges[7]-edges[0]);
ctx.font='14px sans-serif';for(let j=0;j<7;j++){const k=6-j;for(let i=a;i<b;i++){ctx.fillStyle=color(w[i][k]);ctx.fillRect(X(i),Y(edges[j]),920/(b-a)+.4,Y(edges[j+1])-Y(edges[j])+.4)}ctx.fillStyle='#213239';ctx.fillText(p[k]+' hPa',1,Y(levels[j])+4)}ctx.fillStyle='#213239';ctx.fillText(month(a),60,250);ctx.fillText(month(b-1),918,250);ctx.strokeStyle='white';ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(X(t+.5),8);ctx.lineTo(X(t+.5),228);ctx.stroke();$('m').textContent=month(t);$('head').innerHTML='<th>气压</th>'+p.map(z=>'<th>'+z+' hPa</th>').join('');$('data').innerHTML='<th>风速 m/s</th>'+w[t].map(z=>'<td>'+z.toFixed(1)+'</td>').join('')}
$('range').onchange=()=>{const [a,b]=$('range').value.split(',').map(Number);$('t').min=a;$('t').max=b-1;$('t').value=Math.min(Math.max(+$('t').value,a),b-1);draw()};$('t').oninput=draw;draw();</script></html>"""
    (ROOT/"explorer.html").write_text(page.replace("ARRAY",args),encoding="utf-8")

if __name__=="__main__":main()
