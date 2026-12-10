"""Build the offline Chinese field notes from results/ using the standard library."""
from pathlib import Path
from math import sin, cos, pi, ceil
import csv
import json
from html import escape

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"

def rows(name):
    with (OUT / name).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))

def ring(sites, color, title, subtitle):
    marks = []
    for i in range(40):
        a = 2*pi*i/40 - pi/2
        x,y = 75+52*cos(a), 65+52*sin(a)
        marks.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{3.8 if i in sites else 2.7}" fill="{color if i in sites else "#c2cec9"}"/>')
    return f'''<div class="ringcard"><svg viewBox="0 0 150 130" role="img" aria-label="{escape(title)}"><circle cx="75" cy="65" r="52" fill="none" stroke="#ccd5d0"/>{''.join(marks)}<text x="75" y="64" text-anchor="middle" class="ringnum" fill="{color}">10</text><text x="75" y="81" text-anchor="middle" class="ringtxt">个观测站</text></svg><div><b>{title}</b><small>{subtitle}</small></div></div>'''

LABELS = {"uniform10":"均匀 10 站","cluster10":"集中 10 站","free":"无观测","dense40":"全覆盖 40 站"}
STYLES = {"uniform10":("#087662",""),"cluster10":("#b75328",""),"free":("#4e5869","6 4"),"dense40":("#627da0","2 4")}

def forecast_chart(data):
    # The x-axis represents free forecast time in Lorenz-96 model units.
    grouped={k:sorted([(float(r["lead_model_time"]),float(r["mean_rmse"])) for r in data if r["network"]==k]) for k in LABELS}
    W,H=680,182
    l,t,r,b = 38,12,12,34
    xmax=max(max(x for x,y in s) for s in grouped.values())
    ymax=ceil(max(max(y for x,y in s) for s in grouped.values()))
    X=lambda x:l+(W-l-r)*x/xmax
    Y=lambda y:t+(H-t-b)*(1-y/ymax)
    bits=[f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="停止同化后四套试验的全域预报误差">']
    for v in range(ymax+1):
        bits.append(f'<path d="M{l} {Y(v):.1f}H{W-r}" stroke="#dce3df" fill="none"/><text x="{l-8}" y="{Y(v)+4:.1f}" text-anchor="end">{v}</text>')
    for i in range(5):
        x=xmax*i/4
        bits.append(f'<text x="{X(x):.1f}" y="{H-17}" text-anchor="middle">{x:g}</text>')
    bits.append(f'<text x="{(W+l-r)/2}" y="{H-1}" text-anchor="middle">停收观测后的模式时间</text>')
    for k in ("free","dense40","cluster10","uniform10"):
        color,dash=STYLES[k]
        points=" ".join(f"{X(x):.2f},{Y(y):.2f}" for x,y in grouped[k])
        bits.append(f'<polyline points="{points}" stroke="{color}" stroke-width="2.45" stroke-dasharray="{dash or "none"}" fill="none" stroke-linejoin="round"/>')
    bits.append("</svg>")
    return "".join(bits)

CSS = """
:root{--ink:#172b29;--muted:#495c58;--green:#087662;--rust:#a84d29;--rule:#cbd6cf;--paper:#fffefb}
*{box-sizing:border-box}html{background:#e8eeea}body{margin:0;color:var(--ink);font:15px/1.6 "Microsoft YaHei","Noto Sans CJK SC","PingFang SC",Arial,sans-serif}main{margin:24px auto;max-width:890px}.page{background:var(--paper);padding:36px 48px 24px;margin-bottom:20px}.meta,footer{display:flex;justify-content:space-between;color:var(--muted);font-size:11px;letter-spacing:.05em}.meta{border-bottom:2px solid #294941;padding-bottom:9px}.kicker{color:var(--green);letter-spacing:.12em;font-size:12px;font-weight:700;margin:20px 0 4px}h1,h2,h3,p,ul{margin:0}h1{font-size:33px;letter-spacing:-.04em;line-height:1.25;margin:5px 0 9px}h2{font-size:25px;line-height:1.3;margin:5px 0 9px}h3{font-size:18px;margin:15px 0 5px}p{margin:4px 0 8px}.lead{color:var(--muted);font-size:16px;line-height:1.65}.rings{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:9px 0}.ringcard{display:flex;align-items:center;border:1px solid var(--rule);border-radius:6px;padding:0 5px}.ringcard svg{width:52%;flex:none;max-height:129px}.ringcard b{display:block;font-size:17px}small,.note{font-size:12px;color:var(--muted)}.ringnum{font:bold 29px Arial,sans-serif}.ringtxt{font-size:10px;fill:#455b54}.call{background:#edf4ee;border-left:4px solid var(--green);padding:10px 14px;margin:12px 0}.call strong{color:#154b41}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:5px 8px;border-bottom:1px solid #d8dfda}th{font-size:12px;color:var(--muted);font-weight:600}th:first-child,td:first-child{text-align:left}code{font:13px Consolas,monospace}a{color:#075f53;text-underline-offset:2px}.legend{display:flex;flex-wrap:wrap;gap:7px 20px}.legend span{display:inline-flex;align-items:center;gap:4px;font-size:12px}.chart{width:100%;display:block}.chart text{font-size:12px;fill:#40544c}.refs{font-size:12px;margin-top:7px}footer{margin-top:15px;padding-top:7px;border-top:1px solid var(--rule)}@media(max-width:640px){main{margin:0}.page{padding:20px 16px}.rings{gap:5px}.ringcard{flex-direction:column;text-align:center}.ringcard svg{width:100%;height:94px}.ringcard b{font-size:14px}.ringcard small{font-size:11px}.meta{font-size:10px}h1{font-size:27px}th,td{padding:5px 3px}th{font-size:10px}}
@page{size:A4;margin:14mm 15mm 12mm} @media print{html,body{background:#fff}body{font-size:11pt;line-height:1.57}main{max-width:none;margin:0}.page{padding:0;margin:0;break-after:page;background:white}.page:last-child{break-after:auto}h1{font-size:26pt}h2{font-size:20pt}.lead{font-size:11.4pt}.ringcard svg{height:108px}.kicker{margin-top:13px}h3{font-size:14pt}.chart{max-height:165px}.call{padding:7px 13px}.note,small,.refs{font-size:8.5pt}.meta,footer{font-size:8pt}a{color:#075f53}*{-webkit-print-color-adjust:exact;print-color-adjust:exact}}
"""
def main():
    obj=json.loads((OUT/"summary.json").read_text(encoding="utf-8")); n=obj["networks"]; cfg=obj["config"]
    forecast=rows("forecast_summary.csv"); sens=rows("sensitivity_summary.csv")
    paired=obj["paired"]["cluster_minus_uniform"]
    A=n["uniform10"]["analysis_rmse"]; B=n["cluster10"]["analysis_rmse"]
    ratio=100*(1-A/B)
    tab="".join(f'<tr><td>{LABELS[k]}</td><td>{n[k]["analysis_rmse"]:.3f}</td><td>{n[k]["common_unobserved_rmse"]:.3f}</td></tr>' for k in ("free","cluster10","uniform10","dense40"))
    sens_tab="".join(f'<tr><td>{float(d["half_width"]):g} 格</td><td>{float(d["uniform10_mean"]):.3f}</td><td>{float(d["cluster10_mean"]):.3f}</td><td>{int(d["uniform_better_seeds"])}/{int(d["n_seeds"])}</td></tr>' for d in sens if d["metric"]=="analysis_rmse")
    rings=ring(range(0,40,4),"#087662","均匀布站","每 4 个格点设一站")+ring(range(10),"#b75328","集中布站","连续 10 个格点各设一站")
    regional=rows("spatial.csv")
    def region(k):
        values=[float(r["rmse"]) for r in regional if r["network"]==k and int(r["relative_site"])<10]
        return sum(values)/len(values)
    chart=forecast_chart(forecast)
    legend=''.join(f'<span><svg aria-hidden="true" width="24" height="10"><line x1="0" x2="24" y1="5" y2="5" stroke="{STYLES[k][0]}" stroke-width="2.5" stroke-dasharray="{STYLES[k][1] or "none"}"/></svg>{LABELS[k]}</span>' for k in ("uniform10","cluster10","free","dense40"))
    last=max(float(r["lead_model_time"]) for r in forecast)
    def v(k,t):return next(float(r["mean_rmse"]) for r in forecast if r["network"]==k and abs(float(r["lead_model_time"])-t)<1e-9)
    seeds=len(obj["seeds"]); lo,hi=paired["bootstrap95"]
    html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>十个观测站，放在哪里？｜Lorenz-96 资料同化实验</title><style>{CSS}</style><main>
<section class="page"><div class="meta"><span>大气科学 · 数值实验手记</span><span>LORENZ–96　/　资料同化</span></div>
<div class="kicker">01　观测与分析</div><h1>十个观测站，放在哪里？</h1><p class="lead">把一圈理想化大气分成 40 格。经费只够观测 10 格，布站位置会在多大程度上改变我们对整圈大气状态的估计？</p>
<h3>两套站网，共用一场模拟天气</h3><div class="rings">{rings}</div><p>先用 Lorenz-96 模式生成一条已知真值轨迹，再给观测加上随机误差。滤波器只读自己站网的测量值。每个试验里，两套站网共用初始集合和噪声场，重合的站收到完全相同的读数。</p>
<p>更新时，{cfg['members']} 个集合成员提供一条线索。若某站预报偏高的成员往往也在邻格偏高，那么本站观测偏低时，滤波器也会下调邻格估计。相隔很远时，这种样本关联可能不可靠，所以本实验会随距离降低其权重。</p>
<div class="call"><strong>全域平均误差降低 {ratio:.1f}%</strong>。在 {seeds} 组配对试验中，均匀站网有 {paired['positive_count']} 组的全域分析误差更小。集中减均匀的平均差为 {paired['mean']:.3f}，按种子重采样的 95% 区间为 [{lo:.2f}, {hi:.2f}]。</div>
<table><thead><tr><th>站网</th><th>全域 40 格 RMSE</th><th>两稀疏站网均未观测的 23 格 RMSE</th></tr></thead><tbody>{tab}</tbody></table>
<p class="note">在每个周期先按格点计算均方根误差（RMSE），再平均第 {cfg['burn_in']+1}–{cfg['cycles']} 个周期，最后平均 {seeds} 个种子。误差越小越好，单位为模式单位。最后一列固定评分位置；40 站参照组在这些位置有观测。</p>
<h3>如果只关心集中布站的那一段呢？</h3><p>在同一段 10 格上评分，集中站网误差为 {region("cluster10"):.3f}，均匀站网为 {region("uniform10"):.3f}。多照顾一个区域与照顾整圈，会给出不同的选址理由。</p><p class="note">此处先对每个格点计算跨周期 RMS，再取这 10 格和各个种子的均值。它适合比较两套站网在同一区域的表现，与上表的全域 RMSE 采用不同平均顺序。</p>
<footer><span>配套代码　experiment.py　·　lab.ipynb</span><span>1 / 2</span></footer></section>
<section class="page"><div class="meta"><span>大气科学 · 数值实验手记</span><span>LORENZ–96　/　预报检验</span></div><div class="kicker">02　自由预报与稳健性</div><h2>停止接收观测后，优势还能维持多久？</h2><p>取每组试验最后一次更新后的状态起报，分别向前积分每一个集合成员。此后不再读观测，将集合平均预报与继续演化的真值比较。图中每条线是 {seeds} 个试验的平均。</p>
<div class="legend">{legend}</div><p class="note">纵轴　全域预报 RMSE（模式单位）</p>{chart}
<p class="note">均匀和集中站网的起报误差分别为 {v("uniform10",0):.2f} 和 {v("cluster10",0):.2f}，到 {last:g} 个模式时间分别为 {v("uniform10",last):.2f} 和 {v("cluster10",last):.2f}。图的起点只取最后一个周期，与第一页的多周期分析均值口径不同。</p>
<h3>换一个局地化距离，结果会翻转吗？</h3><p>把滤波器信任远处样本关联的距离调短或调长，其他条件和种子保持不变。表中“半宽”以格距计，距离达到半宽的两倍时，该站的直接更新权重为零。</p>
<table><thead><tr><th>局地化半宽</th><th>均匀站网 RMSE</th><th>集中站网 RMSE</th><th>均匀更好的试验数</th></tr></thead><tbody>{sens_tab}</tbody></table>
<p class="note">默认半宽为 4。均匀布站时最远的格点离最近站只有 2 格；集中布站有 16 格距离最近站至少 8 格。这些格点在本次更新中不能直接收到本站网的修正，仍可在后续积分中受邻格影响。</p>
<h3>亲手接下去做的一步</h3><p>保留 10 个站，把它们分成两簇，每簇 5 站，放在环的两端。先写下对两簇之间空白区的预测，再比较三套布站的全域误差。在每套站网各自不同的未观测位置评分时，要把评分位置的改变也算进解释。</p>
<p class="note">研究边界　真值和预报来自同一方程，没有山脉、海陆、仪器系统偏差和模式误差。此处得到的是特定设置下的对照结果，不能换算成真实天气的预报天数或布站收益。</p>
<div class="refs">延伸阅读　<a href="https://nedas.readthedocs.io/en/latest/examples.lorenz96.html">NEDAS 在线实验</a>　·　<a href="https://docs.dart.ucar.edu/en/latest/models/lorenz_96/readme.html">NCAR 模式方程</a>　·　<a href="https://journals.ametsoc.org/abstract/journals/mwre/130/7/1520-0493_2002_130_1913_edawpo_2.0.co_2.xml">Whitaker 与 Hamill 滤波方法</a></div>
<footer><span>配套代码　forecast.py　·　sensitivity.py</span><span>2 / 2</span></footer></section></main></html>"""
    (HERE/"field-notes.html").write_text(html,encoding="utf-8")

if __name__ == "__main__":
    main()
