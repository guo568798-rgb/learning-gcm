"""Produce a standalone Chinese HTML report from the experiment CSVs."""
from pathlib import Path
import csv,json,sys,argparse,math
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gcm'))
from make_report import chart

def rows(d,f):
    with (d/f).open(encoding='utf-8',newline='') as h:return list(csv.DictReader(h))
def table(header,rr):
    return '<div class="scroll"><table><tr>'+''.join('<th>'+x+'</th>' for x in header)+'</tr>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in r)+'</tr>' for r in rr)+'</table></div>'
def mixed(fr):
    names=['风','温','压'];colors=['#006f72','#cf641a','#4657a2']
    return '<div class="bars" aria-label="'+', '.join(f'{names[i]} {100*v:.1f}%' for i,v in enumerate(fr))+'">'+''.join(f'<i style="width:{100*v:.5f}%;background:{colors[i]}"></i>' for i,v in enumerate(fr))+'</div>'+'　'.join(f'{names[i]} {100*v:.1f}%' for i,v in enumerate(fr))
def main():
    p=argparse.ArgumentParser();here=Path(__file__).resolve().parent
    p.add_argument('--results',type=Path,default=here/'results');p.add_argument('--out',type=Path,default=here/'report.html')
    a=p.parse_args();d=a.results
    g=rows(d,'gains.csv');c=rows(d,'subspaces.csv');nl=rows(d,'nonlinear.csv');tr=rows(d,'trajectories.csv')
    se=rows(d,'sensitivity.csv');co=rows(d,'conserved_control.csv');fc=json.loads((d/'forecast_checks.json').read_text())
    def get(U,m,h=12):
        return next(x for x in g if x['T']=='12' and x['L']=='5' and x['m']==str(m) and x['background']==U and x['hours']==str(h))
    inds=[('等温静止','isothermal',2),('分层静止','0',2),('很弱急流','5',2),('弱急流','15',2),('强急流','55',5)]
    ts=[]
    for label,u,m in inds:
        r=get(u,m);ts.append([label,m,f'{float(r["modal_alpha_d_inv"]):.4f}',f'{float(r["modal_gain_energy"]):.3f}',
                                f'{float(r["gain_energy"]):.3f}',f'{math.sqrt(float(r["gain_energy"])):.3f}'])
    gt=table(['基本流','m','最快模态振幅<br>增长率 天⁻¹','12 h 单模态<br>能量倍率','12 h 最优<br>能量倍率','12 h 最优<br>范数倍率'],ts)
    modes=[('锁定 12 h 最优','held_12h_optimal_energy_gain'),('单个最快模态','fastest_eigenmode_energy_gain'),('随机方向中位数','random_median_gain')]
    lines=[(nm,[(float(r['hours']),float(r[k])) for r in tr if r['background']=='0' and float(r['hours'])<=48]) for nm,k in modes]
    lines.append(('各时效重新最优',[(0.,1.)]+[(float(x['hours']),float(x['gain_energy'])) for x in g if x['T']=='12' and x['m']=='2' and x['background']=='0']))
    fig=chart(lines,[0,6,12,18,24,30,36,42,48],[0,.5,1,1.5,2,2.5,3,3.5],'预测时效（小时）','能量倍率','静止分层大气中的有限时间能量增长')
    rr=get('0',2)
    parttable=table(['阶段','风、温、压在扰动能量中的占比'],[[name,mixed([float(rr[tag+'_'+k+'_fraction']) for k in ('KE','T','ps')])] for name,tag in [('初始','initial'),('第12小时','final')]])
    ss=[]
    mapping=[('all','自由选择'),('wind_only','只调风'),('T_only','只调温度'),('ps_only','只调地面气压'),
             ('eigenperiod_ge_24h','只用周期 ≥24 h 的模态'),('eigenperiod_ge_48h','只用周期 ≥48 h 的模态')]
    for k,name in mapping:
        vals=[]
        for U,m in [('0','2'),('15','2'),('55','5')]:
            z=next(z for z in c if z['m']==m and z['background']==U and z['hours']=='12' and z['initial_subspace']==k)
            vals.append(f'{float(z["optimized_energy_gain"]):.3f}')
        ss.append([name,*vals])
    st=table(['允许的初态','静止／m2','弱急流／m2','强急流／m5'],ss)
    nt=[]
    for U,m in [('0',2),('15',2),('55',5)]:
        q=next(r for r in nl if r['background']==U and r['m']==str(m) and r['dt_s']=='120' and r['hours']=='12.0' and r['amplitude_m_s_equiv']=='0.002')
        nt.append([U,m,f'{float(q["continuous_predicted_energy_gain_12h"]):.6f}',f'{float(q["discrete_predicted_energy_gain_12h"]):.6f}',
                   f'{float(q["measured_central_energy_gain"]):.6f}',f'{float(q["terminal_discrete_state_relative_error"]):.2e}'])
    ntable=table(['急流尺度<br>m/s','m','连续时间预测','原时间步的<br>线性预测','非线性中心差分','全态相对误差'],nt)
    rref=next(r for r in co if r['metric']=='operational' and r['hours']=='12');cin=next(r for r in co if r['metric']=='one_layer_invariant' and r['hours']=='12')
    sel=[r for r in se if r['T']=='12' and r['background']=='0' and r['m']=='2']
    sv={r['metric']:float(r['optimized_gain_energy']) for r in sel}
    css='''*{box-sizing:border-box}body{max-width:880px;margin:auto;padding:34px 20px 48px;background:#f7faf8;color:#193944;font:16px/1.72 system-ui,"Microsoft YaHei",sans-serif}header{border-top:6px solid #006f72;padding:19px 0 4px}header small{color:#006b70;font-weight:bold}h1{font-size:clamp(32px,5vw,47px);line-height:1.23;margin:12px 0 15px}h2{font-size:23px;margin:28px 0 7px}p{margin:7px 0 14px}aside{padding:13px 17px;background:#e8f2eb;border-left:4px solid #167e6d}svg{width:100%;height:auto;border:1px solid #d5e2dc;border-radius:9px;background:white}svg text{fill:#384b59;font:12px system-ui,sans-serif} .scroll{overflow:auto}table{background:white;border-collapse:collapse;width:100%;font-size:14px}td,th{text-align:right;border-bottom:1px solid #dae2de;padding:8px}td:first-child,th:first-child{text-align:left}th{background:#e9f2ec}a{color:#006d71}.bars{min-width:180px;display:flex;height:11px;background:#eef2f0;border-radius:5px;overflow:hidden;margin:5px 0}.bars i{display:block}.caption{font-size:14px;color:#4b626a}'''
    a.out.write_text(f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>有限时间扰动最优增长</title><style>{css}</style><header><small>实际 GCM 的可预报性实验　/　有限时间奇异向量</small><h1>没有指数增长的模态，<br>初始误差还会变大吗？</h1><p>在上一实验的同一个球面原始方程核心中，固定背景、纬向波数和总初始误差，改变误差在风、温度、地面气压与空间位置上的分配。结果回答的是“这 12 小时里最能增长的初态是什么”。</p></header>
<aside><b>会。</b> 五层、分层静止大气的 m=2 模态均无可测指数增长，12 小时的最优干扰动能量却能增至 <b>2.696 倍</b>，对应范数 1.642 倍。这是当前选定的风温压二次型的增长，不等于系统凭空产生总能量。</aside>
<h2>01　同一初始能量能带来多大差别？</h2>{gt}<p class="caption">主表为 T12、五层。弱和强急流的顶端外推风速尺度分别为 15 与 55 m/s，很弱急流为 5 m/s。最优在每个 m 内求解。出发点为一对相位等价的正负傅里叶分量。</p>
{fig}<p class="caption">“锁定”曲线始终跟随同一个 12 h 最优初态；“重新最优”每一时效各选一次初态。二者在第 12 小时相交。随机样本为该范数白化后各方向等权的 256 个复向量，仅用来说明几何上的典型方向，不代表真实分析误差分布。</p>
<h2>02　哪些初始误差最重要？</h2>{parttable}<p>分层静止个例的最优初值将约 91% 的度量能量分给温度；到第 12 小时约 86% 转入风项。把调整自由度限制在不同变量或不同模态周期之后，最优结果随之改变。</p>{st}
<p class="caption">周期筛选按连续线性算子的 |Im λ| 实施；零频模态保留。先对选中模态在能量内积中做正交化，允许它们任意叠加。该筛选没有强制地转平衡。</p>
<h2>03　范数变了，增长也会变</h2><p>采用干业务型度量，以风方差、(cₚ/Tᵣ)×温度方差和 R<sub>d</sub>Tᵣ×对数地面气压方差求和，层厚用于垂直加权。Tᵣ 为 300 K。地形平坦，基础地面气压处处等于参考气压，因此对数地面气压的一阶扰动就是 p′<sub>s</sub>/p₀。三个权重均为正。</p>
<p>在五层静止 m=2 个例中，温度权重减半与加倍，12 h 重新优化的能量倍率分别为 {sv['T_half']:.3f} 和 {sv['T_double']:.3f}。将参考温度改为 270 K 得 {sv['Tref270']:.3f}。一层、等温、静止模型提供一个可手算的对照：原核心的离散静力系数为 ln 2，用 Tᵣ=270 K 并将温度权重再乘以 ln 2，便能严格抵消风与温压的线性交换。其 12 h 最大能量倍率是 {float(cin['max_energy_gain']):.12f}，同一模型用默认权重是 {float(rref['max_energy_gain']):.3f}。该守恒权重的推导只适用于这里的一层模型。</p>
<h2>04　放回原始非线性模式</h2><p>把连续切线模型求得的最优种子分别按正负号加入原状态，同时独立积分未扰动控制。测试两种振幅和两个时间步。下表为 0.002 m/s 等效范数、步长 120 秒的第 12 小时；误差是在完整风温压能量范数下算出的末态差异。</p>{ntable}
<p>另外，用原非线性模型对 6 h 预报代价作独立方向差分，所得梯度与离散伴随预测的相对差为 {fc['relative_gradient_error']:.2e}。初值整体平移三个经度格点后，非线性末态也作同样平移，相对差为 {fc['translated_full_nonlinear_state_relative_error']:.2e}。</p>
<p class="caption">这些倍率针对理想干大气、小扰动、规定波数和规定内积。它们不能直接解释为真实预报误差的增长率；也没有计入观测网络、不均匀的初值不确定性和湿物理过程。完整公式、复现步骤与练习见 README.md。<a href="https://journals.ametsoc.org/view/journals/atsc/69/2/jas-d-11-048.1.xml">干能量奇异向量在大气科学中的应用</a> · <a href="https://github.com/guo568798-rgb/learning-gcm/commit/0aaaaf819a9c436fee6375aa2f7ea05de9fac78c">原始动力核心</a></p></html>''',encoding='utf8')
if __name__=='__main__':main()
