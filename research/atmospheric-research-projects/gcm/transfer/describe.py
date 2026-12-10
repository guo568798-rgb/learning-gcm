"""Render the independent resolution and diffusion results as a portable HTML report."""
from pathlib import Path
import argparse,csv,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from make_report import chart

def read(d,n):
    with (d/n).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))

def main():
    a=argparse.ArgumentParser(description=__doc__);here=Path(__file__).resolve().parent
    a.add_argument('--results',type=Path,default=here/'results');a.add_argument('--out',type=Path,default=here/'report.html')
    a=a.parse_args();d=a.results
    peaks=read(d,'peaks.csv'); pr=read(d,'prolongation.csv');eady=read(d,'eady.csv')
    high=read(d,'high_scan.csv');vert=read(d,'vertical_scan.csv')
    names={'inviscid':'无耗散','fixed_0.1':'固定弱耗散','fixed_1':'固定强耗散','cutoff_0.5':'截断处固定'}
    def group(T,L,t): return next(r for r in peaks if int(r['T'])==T and int(r['L'])==L and r['diffusion']==t)
    levels=[12,16,20,24,32,40,48]
    fig=chart([(name,[(T,float(group(T,5,tag)['peak_m'])) for T in levels]) for tag,name in names.items()],
              [12,16,20,24,32,40,48],[0,5,10,15,20,25,30,35],'水平谱截断 T','增长最快的纬向波数 m','五层模式所有可解析非零波数的最快模态')
    def tab(headers,rows):
        return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(z)+'</td>' for z in row)+'</tr>' for row in rows)+'</tbody></table></div>'
    rows=[]
    for T,L in [(20,5),(32,5),(40,5),(48,5),(20,9),(32,9),(40,9)]:
        for t in ('inviscid','fixed_1'):
            r=group(T,L,t)
            p=next(v for v in pr if int(v['T_from'])==T and int(v['L'])==L and v['diffusion']==t)
            rows.append([f'T{T}/{L}',names[t],r['peak_m'],f'{float(r["growth_per_day"]):.3f}',
                        f'{float(r["top_20pct_degree_ke"])*100:.2f}%',
                        f'{float(p["new_degree_acceleration_per_day"]):.2e}'])
    table=tab(['水平/层数','耗散','峰值 m','振幅增长率<br>天⁻¹','最末 20% 总阶<br>动能占比','新解析总阶上的风加速度<br>每天／单位初始风幅'],rows)
    extra=[]
    for T,L in [(64,5),(80,5),(96,5),(64,9),(32,13),(32,17)]:
        rr=[r for r in high+vert if int(r['T'])==T and int(r['L'])==L]
        w=max(rr,key=lambda r:float(r['growth_per_day']))
        extra.append([f'T{T}/{L}',len(rr),w['m'],f'{float(w["growth_per_day"]):.3f}'])
    ht=tab(['水平/层数','测试波数个数','所测最快 m','增长率 天⁻¹'],extra)
    et=tab(['σ 顶/底','层厚 km','N，s⁻¹','垂直风差 m/s','Eady 波长 km','等效 m','Eady 增长 天⁻¹'],
           [[f"{r['sigma_top']}/{r['sigma_bottom']}",f"{float(r['H_m'])/1000:.2f}",f"{float(r['N_s_inv']):.4f}",
             f"{float(r['deltaU_m_s']):.1f}",f"{float(r['Eady_wavelength_km']):.0f}",f"{float(r['Eady_equivalent_zonal_m']):.1f}",
             f"{float(r['Eady_growth_d_inv']):.3f}"] for r in eady if r['L']=='5'])
    css='''*{box-sizing:border-box}body{max-width:900px;margin:auto;padding:36px 20px 55px;color:#193a41;background:#f7faf8;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif}header{border-top:6px solid #006f72;padding:18px 0 5px}header small{color:#08716b;font-weight:700}h1{font-size:clamp(31px,5vw,48px);line-height:1.22;margin:9px 0 15px}h2{font-size:24px;margin-top:30px;margin-bottom:6px}p{margin:8px 0 14px}aside{background:#e4f1ea;padding:13px 17px;border-left:4px solid #08766e}svg{width:100%;height:auto;background:white;border:1px solid #d6e1de;border-radius:8px}svg text{fill:#354b52;font:12px system-ui,sans-serif} .scroll{overflow:auto}table{border-collapse:collapse;background:white;width:100%;font-variant-numeric:tabular-nums;text-align:right;font-size:14px}td,th{padding:6px 10px;border-bottom:1px solid #dbe3df}td:first-child,th:first-child{text-align:left}th{background:#eaf2ee}a{color:#086c70}.caption{font-size:14px;color:#486064}'''
    body=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>球面急流的短波收敛性</title><style>{css}</style><header><small>大气动力学实验　/　分辨率、物理尺度与模态复核</small><h1>网格越细，增长最快的波<br>就应该越短吗？</h1><p>母实验在同一个球面急流上得到了两个消息。波数 5 的增长率缓慢趋稳，而最快波数从 8 移到了 14。这里用独立推导的切线方程、更细的网格和三种耗散设定检验这个矛盾。</p></header>
<aside><b>结果</b>　五层无耗散计算中的谱峰随分辨率明显移动，并将大部分风扰动动能堆在最高几个谱阶。若让同一个物理尺度上的波在每个网格上都以相同速率衰减，最强波数和增速会稳定。改变垂直层数还能改变两支竞争模态的排序。因此，当前未耗散谱峰不能直接解读为大气最危险的物理波长。</aside>
<h2>01　把耗散率钉在同一波长</h2><p>球谐总阶 ℓ 控制总水平尺度。这里的八阶扩散使振幅按 [ℓ(ℓ+1)]⁴ 的比例衰减，保留总阶 0 和 1。固定弱、强耗散分别使 ℓ=20 的振幅以 0.1、1 天⁻¹ 衰减，在各分辨率上保持同一物理扩散系数。“截断处固定”使最高总阶 ℓ=T 在两天内衰减一个 e 倍；换网格时其物理扩散系数也改变。以下比较维持同一纬向基本流，以隔离扰动阻尼的作用。</p>
{fig}<p class="caption">每个水平分辨率都遍历了 m=1…T。T32、T40 和 T48 的固定弱耗散都给出 m=13，固定强耗散都给出 m=8。后者的波长按纬度 39.2° 换算约为 3878 km。</p>
<h2>02　把粗网格模态放进细网格</h2><p>保持原有谱系数，新增总阶全部置零；在相同扩散系数的更细网格 H=min(2T,T+24) 计算瞬时风倾向。若原模态就是细网格的本征模态，所有新增总阶上的倾向都应为零。表中末列用初始风均方根归一，可以直接比较不同模态。该值是一项瞬时检验，不是经过若干天后的预报误差。</p>{table}
<p>九层 T32 的无耗散峰值落在 m=11，T40 则由 m=31 短波以微弱优势取代它。谱尾动能占比可区分这两支。五层 T48 的无耗散峰值有约七成动能位于最下层。对这一支，局地背景风速与波相速相差不到 2 m/s 的格点只占约千分之一的扰动动能。这是启发式指标；它无法排除薄临界层对能量或位涡传输的影响。</p>
<h2>03　加密到 T96 和 17 层后</h2><p>最高分辨率使用选定波数抽查。表内“所测最快”仅代表这些候选；没有搜索的波数可能更快。五层较高分辨率的短波峰仍在移动，而其增长率并未随 T 单调增大。垂直加密试验显示，T32 所抽查的 13 层和 17 层响应主要集中在波数 10 或 11。</p>{ht}
<h2>04　教材里的 Eady 尺度能解释哪一支？</h2><p>从同一基本流在 39.23°N 的位势高度、位温与纬向风计算厚度 H、平均浮力频率 N 和垂直切变。对常切变、常层结的局地 Eady 模式，振幅增长率近似 0.31|f| |ΔU|/(HN)，最快波长近似 (2π/1.61)NH/|f|。以下只改变取样层段，所有数值均取自五层基本流。</p>{et}
<p>天气尺度的增长时间与波长量级与 Eady 理论相容，精确的等效波数会随所取的深度改变。这里有球面纬向急流、离散层和较强水平切变。局地 Eady 估算缺少这些自由度，无法唯一预言主导波数，也无法验证精细谱尾上是否存在真实的不稳定机制。此前的两层 Phillips 模式同样不能直接数值对应。</p>
<h2>可复核的证据</h2><p>独立的单波数解析切线程序显式求导质量收支、静力、球面梯度、垂直输送及绝热加热。各选定分辨率再用原模型完整非线性倾向的随机方向中心差分复查。所有原始扫描、峰值、能量权重、谱延拓和 Eady 输入都保存在 results 目录；README.md 给出复现顺序。未进行临界层位涡通量收支或新耗散方案的有限振幅生命周期积分。</p>
<p class="caption"><a href="https://www.atmosp.physics.utoronto.ca/people/pjk/aofd/aofd-toronto.pdf">大气与海洋流体动力学中 Eady 模式的推导</a> · <a href="https://doi.org/10.1256/qj.06.12">标准干动力核心斜压波试验</a> · <a href="https://github.com/guo568798-rgb/learning-gcm/commit/0aaaaf819a9c436fee6375aa2f7ea05de9fac78c">固定上游版本</a></p></html>'''
    a.out.write_text(body,encoding='utf-8')
if __name__=='__main__':main()
