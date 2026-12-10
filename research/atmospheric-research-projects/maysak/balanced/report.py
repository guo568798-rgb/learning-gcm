"""Self-contained Chinese report for the Maysak pressure × wind integrations."""
from pathlib import Path
import csv,json,sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[1]/'gcm'))
from make_report import chart
def read(f):
    return list(csv.DictReader((D/'results'/f).open(encoding='utf8',newline='')))
def main():
    ss=read('summary.csv');ts=read('adjustment.csv');br=read('first_missing.csv')
    ce=read('wind_response_centroid.csv');f=json.loads((D/'fields/P1W1.json').read_text())
    names={'P0W0':'原状态','P1W0':'仅加气压','P0W1':'仅加环流','P1W1':'气压与环流'}
    fig=chart([(n,[(int(r['hour']),float(r['launch_point_ps_anomaly_hPa'])) for r in ts if r['run']==k and int(r['hour'])<=6]) for k,n in names.items()],
              [0,1,2,3,4,5,6],[-15,-12,-9,-6,-3,0,3],'起报后小时','固定起点相对原状态的气压差（hPa）','压力和风的四种组合在前六小时的演变')
    tab=''
    for r in ss:
        tag=r['run'];err=r['vorticity_error_48h_km']; sub=r['vorticity_subgrid_error_48h_km']
        tab+=f"<tr><td>{names[tag]}</td><td>{float(r['initial_regional_dry_wind_accel_m_s_h']):.2f}</td><td>{float(r['launch_point_ps_anomaly_hPa_6h']):+.2f}</td><td>{r['pressure_fixes']}/9</td><td>{r['vorticity_fixes']}/9</td><td>{float(err):.0f}</td><td>{float(sub):.0f}</td></tr>" if err else f"<tr><td>{names[tag]}</td><td>{float(r['initial_regional_dry_wind_accel_m_s_h']):.2f}</td><td>{float(r['launch_point_ps_anomaly_hPa_6h']):+.2f}</td><td>{r['pressure_fixes']}/9</td><td>{r['vorticity_fixes']}/9</td><td>失联</td><td>失联</td></tr>"
    i48=read('interaction.csv')[-1];cen=next(r for r in ce if r['run']=='P1W1' and r['hour']=='48')
    css='''*{box-sizing:border-box}body{max-width:880px;margin:auto;padding:35px 20px 50px;background:#f8faf7;color:#193843;font:16px/1.72 system-ui,"Microsoft YaHei",sans-serif}header{border-top:6px solid #0a716e;padding:18px 0 4px}header small{color:#086b6c;font-weight:700}h1{font-size:clamp(32px,5vw,47px);line-height:1.24;margin:9px 0 16px}h2{font-size:23px;margin:27px 0 6px}p{margin:7px 0 14px}aside{background:#e6f1ec;border-left:4px solid #09786e;padding:13px 16px}svg{width:100%;height:auto;border:1px solid #d9e2dc;border-radius:9px;background:white}svg text{font:12px system-ui,sans-serif;fill:#354c54}.scroll{overflow:auto}table{border-collapse:collapse;background:white;width:100%;font-size:14px}td,th{text-align:right;border-bottom:1px solid #d8e2da;padding:7px}td:first-child,th:first-child{text-align:left}th{background:#e7f0eb}.caption{font-size:14px;color:#50646b}a{color:#006d6c}'''
    doc=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>美莎克的气压与环流配对实验</title><style>{css}</style><header><small>美莎克 2020　/　实际 GCM 的四组配对积分</small><h1>给低压配上环流，<br>能留住它，也能带对它吗？</h1><p>2020 年 9 月 1 日 00 UTC 起报，保持 ERA5 初始环境、T21 八层模型、1200 秒步长和全部参数一致。低压与环流叠加在起报时已经识别出的同一个粗网格点，位于 24.92°N、123.75°E。JMA 后续位置只用于评分。</p></header>
<aside><b>低压异常能在起点附近维持得更久，但轨迹没有得到修复。</b> 同样约 −11.8 hPa 的起始扰动，只改气压时，第 6 小时原点仅剩 −1.16 hPa；配上近似梯度风后为 −11.09 hPa。联加组在第 42 小时已无满足原规则的 850 hPa 涡度候选，没有可评分的 48 小时风暴位置。</aside>
<h2>01　前六小时是怎样调整的？</h2>{fig}<p class="caption">曲线是固定经纬度的地面气压相对同期原态之差。它能同时受传播、平流和局地生成影响，不能直接读作移动风暴的中心气压。仅加环流也会使气压下降。</p>
<div class="scroll"><table><tr><th>处理</th><th>初始干风加速度差<br>(m/s)/小时</th><th>6 h 原点气压差<br>hPa</th><th>气压追踪</th><th>涡度追踪</th><th>48 h 涡度误差<br>km</th><th>48 h 亚网格<br>误差 km</th></tr>{tab}</table></div>
<p class="caption">加速度差是原核心的完整干动力倾向相对无扰动状态之差，在起点 1600 km 内按面积和层厚取风矢量均方根。轨迹继承母实验的邻域门槛和连线规则，9 次检查间隔 6 小时。亚网格误差只在原始格点涡度极大值附近二次曲面拟合通过时记入。</p>
<h2>02　这股风满足什么平衡？</h2><p>起始气压采用标准差 900 km 的高斯型下降，名义中心 −12 hPa；在扣除全球均值、投影到 T21 后，实际中心为 {f['actual_min_pressure_increment_hPa']:.2f} hPa。每一层取起点一个标准差内的平均温度，通过圆形流线的气压梯度力、科氏力和曲率项求出北半球气旋式切向风。解析最大风速为 {f['max_analytic_speed_m_s']:.2f} m/s，谱投影后为 {f['max_resolved_speed_m_s']:.2f} m/s。</p>
<p>在 250—1800 km 环带内，使用初始纬度的常 f 计算，投影后径向力残差约为气压梯度力的 {100*f['projected_f0_radial_relative_residual']:.1f}%；换成格点真实 f，残差升至 {100*f['projected_local_f_radial_relative_residual']:.1f}%。该构造没有平衡既有涡旋与背景风的交叉项，也没有加入暖心温度、边界层入流或湿物理增量。原模式上的初始干风加速度差降小，有助解释前几小时，但不能据此称整个真实初态达到平衡。</p>
<h2>03　为什么没有 48 小时的“改善距离”？</h2><p>原态和仅加气压组的可追踪涡度特征从起点到 48 小时均移动约 616 km，相对 JMA 终点的格点偏差同为 1075 km；JMA 起终点相距约 1367 km。仅加环流和联加组在第 42 小时，整个预定搜索域都没有达到门槛的局地涡度峰。强制给它们匹配一个点，会改变评价问题。</p>
<p>另取固定区域，计算加入扰动后 850 hPa 风差平方的面积加权球面重心。联加组该重心到第 48 小时位于 {float(cen['response_lat']):.2f}°N、{float(cen['response_lon']):.2f}°E，较自身初态移动 {float(cen['displacement_from_own_launch_km']):.0f} km。它追踪的是“风场在哪里受干预影响”，不能当作风暴位置。四组的因子交互项在 48 小时的区域风均方根为 {float(i48['RMS_factorial_interaction_wind850_m_s']):.2f} m/s，说明联加响应也并非两次单独响应的严格线性和。</p>
<p class="caption">单个台风、一个幅度和半径，且分辨率无法解析内核。这项结果支持“初态快速调整是早期压强异常衰减的一个来源”；它不能证明后续路径误差由某一机制单独造成。README.md 给出几何推导、字段、程序和复现命令。<a href="https://journals.ametsoc.org/view/journals/mwre/138/4/2009mwr2943.1.xml">三维涡旋初始化文献</a> · <a href="https://www.jma.go.jp/jma/jma-eng/jma-center/rsmc-hp-pub-eg/besttrack.html">JMA 路径资料</a></p></html>'''
    (D/'report.html').write_text(doc,encoding='utf-8')
if __name__=='__main__': main()
