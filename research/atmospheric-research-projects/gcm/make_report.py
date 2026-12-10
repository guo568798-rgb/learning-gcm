"""Create a portable Chinese research brief with inline, data-derived SVG figures."""
import argparse,csv,html,json,math
from pathlib import Path
import numpy as np

def read(p):
    with p.open(encoding='utf-8',newline='') as f: return list(csv.DictReader(f))
def val(row,key): return float(row[key])
COLORS=['#006f72','#cf641a','#4253a4','#9f4779','#7e6f3a']
def chart(series,xt,yt,xlabel,ylabel,desc,yformat=lambda a:f'{a:g}'):
    x0,x1,y0,y1=62,664,49,252
    xp=lambda v: x0+(v-xt[0])/(xt[-1]-xt[0])*(x1-x0)
    yp=lambda v: y1-(v-yt[0])/(yt[-1]-yt[0])*(y1-y0)
    bits=[f'<svg viewBox="0 0 705 305" role="img"><title>{desc}</title>']
    for y in yt:
        bits.append(f'<path d="M{x0} {yp(y):.1f} H{x1}" stroke="#d9e4e8"/><text x="{x0-8}" y="{yp(y)+4:.1f}" text-anchor="end">{yformat(y)}</text>')
    for x in xt: bits.append(f'<text x="{xp(x):.1f}" y="{y1+17}" text-anchor="middle">{x:g}</text>')
    for n,(name,points) in enumerate(series):
        col=COLORS[n]
        pts=' '.join(f'{xp(x):.2f},{yp(y):.2f}' for x,y in points)
        bits.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.4"/>')
        if len(points)<25:
            bits.extend(f'<circle cx="{xp(x):.2f}" cy="{yp(y):.2f}" r="2.8" fill="{col}"/>' for x,y in points)
        lx=x0+n*(x1-x0)/len(series)
        bits.append(f'<path d="M{lx:.1f} 20 h18" stroke="{col}" stroke-width="3"/><text x="{lx+23:.1f}" y="24">{name}</text>')
    bits.append(f'<text x="{(x0+x1)/2}" y="298" text-anchor="middle">{xlabel}</text><text x="15" y="155" transform="rotate(-90 15 155)" text-anchor="middle">{ylabel}</text></svg>')
    return ''.join(bits)

def map_svg(fields,arr,day,lim):
    lats=arr['lat_deg']
    edges=np.r_[-90,(lats[1:]+lats[:-1])/2,90]
    ny,nx=fields.shape
    x0,x1,y0,y1=42,560,20,206
    out=[f'<svg viewBox="0 0 580 248" role="img"><title>第{day}天地面气压扰动，单位 hPa</title><defs><clipPath id="crop{day}"><rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}"/></clipPath></defs><g clip-path="url(#crop{day})">']
    def color(z):
        f=min(1,abs(z)/lim)
        end=np.array([158,58,35] if z>=0 else [42,82,158])
        rgb=np.rint((1-f)*np.array([249,247,242])+f*end).astype(int)
        return '#%02x%02x%02x'%tuple(rgb)
    dx=(x1-x0)/nx
    for i in range(ny):
        top=y0+(90-edges[i+1])/180*(y1-y0)
        h=(edges[i+1]-edges[i])/180*(y1-y0)
        for j in range(nx+1):
            col=color(fields[i,j%nx])
            out.append(f'<rect x="{x0+(j-.5)*dx:.2f}" y="{top:.2f}" width="{dx+.12:.2f}" height="{h+.1:.2f}" fill="{col}"/>')
    out.append('</g>')
    for la in (-60,0,60):
        yy=y0+(90-la)/180*(y1-y0)
        out.append(f'<text x="37" y="{yy+4:.1f}" text-anchor="end">{la}°</text>')
    for lon in (0,90,180,270,360):
        out.append(f'<text x="{x0+(x1-x0)*lon/360:.1f}" y="225" text-anchor="middle">{lon}°</text>')
    return ''.join(out)+'</svg>'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    d=Path(__file__).parent
    p.add_argument('--results',type=Path,default=d/'results');p.add_argument('--out',type=Path,default=d/'report.html')
    a=p.parse_args()
    sp=read(a.results/'spectra.csv')+read(a.results/'shortwave.csv')
    sums=read(a.results/'integration_summary.csv')
    jets={T:sorted([(int(r['m']),val(r,'growth_d-1')) for r in sp if int(r['T'])==T and r['levels']=='5' and r['jet_scale_m_s']=='55']) for T in (12,16,20,24)}
    fig1=chart([(f'T{T}',x) for T,x in jets.items()],[1,4,8,12,16,20],[0,.2,.4,.6,.8,1.,1.2],'纬向波数 m','最大振幅增长率（天⁻¹）','不同水平分辨率的自由增长率')
    sel=lambda T:[r for r in sums if int(r['T'])==T and r['dt_s']=='1800' and r['init_rms_m_s']=='0.01'][0]
    ctr=sel(16); big=[r for r in sums if r['days']=='8'][0]
    samples=[r for r in sums if r['T']=='16' and ((r['init_rms_m_s']=='0.01' and r['dt_s']=='900') or r['init_rms_m_s'] in ('0.1','1.0'))]
    lines=[('线性解',[(i/4,val(ctr,'predicted_growth_d-1')*i/4/math.log(10)) for i in range(33)])]
    for r in samples:
        rr=read(a.results/'trajectories'/(r['run']+'.csv'))
        lines.append((r['init_rms_m_s']+' m/s',[(val(q,'day'),math.log10(val(q,'wind_rms_m_s')/val(r,'init_rms_m_s'))) for q in rr]))
    fig2=chart(lines,[0,1,2,3,4,5,6,7,8],[0,.5,1,1.5,2,2.5],'模式日','相对初始风幅（对数轴）','不同初幅的涨幅与指数外推',lambda v:f'{10**v:.2g}×')
    with np.load(a.results/'nonlinear_maps.npz') as maps:
        lim=math.ceil(max(abs(maps[f'ps_anom_hPa_d{j}']).max() for j in (4,8))/10)*10
        figs=''.join(f'<figure><h3>第 {day} 天</h3>{map_svg(maps[f"ps_anom_hPa_d{day}"],maps,day,lim)}</figure>' for day in (4,8))
    tab=''
    for T in jets:
        spec=dict(jets[T])
        m,g=max(jets[T],key=lambda z:z[1])
        f='—' if T==24 else f'{val(sel(T),"fitted_0_3d_wind_growth_d-1"):.5f}'
        tab+=f'<tr><td>T{T}</td><td>{spec[5]:.5f}</td><td>{f}</td><td>{m}</td><td>{g:.5f}</td></tr>'
    U=[r for r in sp if all([r['T']=='16',r['levels']=='5',r['m']=='5'])]
    U.sort(key=lambda r:int(r['jet_scale_m_s']))
    jetsens='、'.join(f"{r['jet_scale_m_s']} m/s 时 {val(r,'growth_d-1'):.3f}" for r in U)
    L=sorted([(int(r['levels']),val(r,'growth_d-1')) for r in sp if r['T']=='16' and r['m']=='5' and r['jet_scale_m_s']=='55'])
    levels='、'.join(f'{l} 层为 {v:.3f}' for l,v in L)
    dt=read(a.results/'time_step_spectrum.csv')
    dtinfo='、'.join(f"{r['dt_s']} 秒为 {val(r,'discrete_growth_d-1'):.6f}" for r in dt if r['asselin_filter']=='0.06' and r['dt_s'] in ('1800','900'))
    budget=d/'review'/'results'/'kinetic_budget.json'
    energy=''
    if budget.exists():
        v=json.loads(budget.read_text(encoding='utf-8'))
        cc=v['contributions']
        energy=f'<h2>04　扰动从哪里获得动能？</h2><p>对 T16 的 m=5 模态，以 2 倍扰动动能归一，气压梯度做功 {v["pressure_work_total_per_day"]:+.5f} 天⁻¹，水平平流及科氏项合计 {cc["horizontal_advection_and_coriolis"]:+.5f} 天⁻¹，背景纬向风的垂直平流 {cc["vertical_advection_of_mean_wind"]:+.5f} 天⁻¹。三项之和与特征值之差为 {v["growth_closure_abs_per_day"]:.2e} 天⁻¹。压力功在此模态为正，水平和垂直项均净取走扰动动能。这个瞬时动能预算尚不能给出完整的可用位能循环。</p>'
    g=val(ctr,'predicted_growth_d-1')
    css='''*{box-sizing:border-box}body{max-width:850px;margin:0 auto;padding:45px 25px 60px;background:#f8faf8;color:#203744;font:16px/1.72 system-ui,"Microsoft YaHei",sans-serif}header{border-top:6px solid #006f72;padding:24px 0 8px}h1{font-size:clamp(30px,5vw,52px);letter-spacing:-1px;line-height:1.25;margin:9px 0 20px}h2{font-size:24px;padding-top:13px;margin:26px 0 6px}header small{font-weight:700;color:#006b6d}p{margin:9px 0 18px}figure{margin:12px 0}svg{width:100%;height:auto;background:#fff;border-radius:9px;border:1px solid #d9e2df}svg text{fill:#384953;font:12px system-ui,sans-serif}table{width:100%;border-collapse:collapse;background:#fff;font-size:14px}td,th{padding:9px;border-bottom:1px solid #dee5e1;text-align:right}td:first-child,th:first-child{text-align:left}figcaption,.note,footer{font-size:14px;color:#4e626a}.maps{display:grid;grid-template-columns:1fr 1fr;gap:12px}h3{font-size:17px;margin:4px 0}a{color:#006d71}aside{background:#e6f2ed;padding:13px 19px;border-left:4px solid #0b7770}pre{overflow:auto} @media(max-width:620px){.maps{grid-template-columns:1fr}th,td{padding:5px;font-size:12px}body{padding:24px 12px}}'''
    doc=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>球面急流的扰动增长</title><style>{css}</style><header><small>大气动力学实验　/　原始方程 · 谱模式</small><h1>球面急流上的波，<br>多久能翻一倍？</h1><p>用同一个立体干大气检验两条独立的计算路线。一路线在平衡急流旁求出每个波的增长率，另一路线直接积分完整的非线性方程，观察长达八天的演变。</p></header>
<aside><b>主结果</b>　在 T16、五层、纬向波数 5 的设定下，小扰动的风幅约 {math.log(2)/g*24:.1f} 小时翻一倍。振幅达到数米每秒后，线性外推逐渐失效。哪一个波长增长最快，比这条固定波数的增长率更依赖分辨率。</aside>
<h2>01　分辨率能改变最快的波长</h2><p>基本流的峰值位于南北纬约 39.2°，纬向风随高度增强。每一层的温度都由同一动力核心的静力矩阵反算。三个较粗网格均扫描了所有可解析的非零纬向波数。T24 只抽算了部分波数，连线只用于引导阅读。</p>
<figure>{fig1}<figcaption>每一点代表该波数增长最快的特征模态。横轴越靠右，沿纬圈的波长越短。相同的纬向波数仍可有不同的纬向风剖面与垂直模态结构。</figcaption></figure>
<table><thead><tr><th>截断</th><th>m=5 切线预测<br>天⁻¹</th><th>m=5 实积分<br>天⁻¹</th><th>扫描峰值 m</th><th>峰值<br>天⁻¹</th></tr></thead><tbody>{tab}</tbody></table><p class="note">实积分列使用 0.01 m/s 种子、1800 秒时间步长，从第 0 至 3 天拟合振幅对数斜率。T24 的“峰值”仅就采样点而言，T24 未执行这组积分。所有增长率均指振幅；动能指数率是其两倍。</p>
<h2>02　哪一天开始偏离线性预测？</h2><figure>{fig2}<figcaption>纵轴按对数刻度表示初值的多少倍。弱扰动两组运行五天，最强组运行八天。对照组也从同一背景独立前进。</figcaption></figure>
<p>以 1 m/s 起步，第 8 天风扰动均方根为 <b>{val(big,'last_rms_m_s'):.2f} m/s</b>，线性外推已达到 {val(big,'last_linear_pred_m_s'):.1f} m/s。各配对积分中，无扰动控制相对其初态的最大风偏移为 {max(val(r,'max_control_wind_drift_m_s') for r in sums):.2e} m/s，全球质量最大相对漂移为 {max(val(r,'max_abs_global_mass_relative_error') for r in sums):.2e}。</p>
<h2>03　气压波怎样变形？</h2><p>这两张全球图采用同一色标。蓝色为低于同一时间控制的地面气压，红色为高于控制，白色为 0，深色对应 ±{lim} hPa。图中的经度从 0° 向东增加，北在上方。各矩形对应原模式格点。</p><div class="maps">{figs}</div>
{energy}<h2>稳健性和解释边界</h2><p>固定 T16、m=5 考察急流强度，振幅增长率依次为{jetsens} 天⁻¹。保持 55 m/s 的顶端尺度，改变垂直分层后，{levels} 天⁻¹。这里展示分辨率敏感性，不能据此外推连续极限。</p>
<p>双时间层增幅矩阵单独给出滤波后的增长率，{dtinfo} 天⁻¹。结果接近完整积分。与原动力核共用离散方程意味着二者的一致属于内部检验。外部基准比较仍需要相同初始化和分辨率下的独立动力模型。</p>
<p class="note">设置为无水汽、无外强迫、无地形、无超扩散。长期强扰动结果可能受未解析尺度和截断影响。此实验未采用 Jablonowski–Williamson 的标准公式，不能用于声称通过其正式基准。</p><footer>复现命令、公式和实验题目见同目录 README.md。<a href="https://github.com/guo568798-rgb/learning-gcm/commit/0aaaaf819a9c436fee6375aa2f7ea05de9fac78c">固定版动力核心</a> · <a href="https://doi.org/10.1256/qj.06.12">动力核斜压波基准论文</a> · <a href="https://journals.ametsoc.org/view/journals/atsc/33/8/1520-0469_1976_033_1454_biotsn_2_0_co_2.xml">球面正则模态研究</a></footer></html>'''
    a.out.write_text(doc,encoding='utf-8')

if __name__=='__main__': main()
