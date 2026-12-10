"""Build a standalone Chinese field guide by embedding the projects' measured figures."""
from pathlib import Path
import argparse,base64,html,json

HERE=Path(__file__).resolve().parent
SUITE=HERE.parent
def esc(s):return html.escape(str(s))
def visual(path,alt,caption):
    b=(SUITE/path).read_bytes()
    src='data:image/svg+xml;base64,'+base64.b64encode(b).decode('ascii')
    return f'<figure><img src="{src}" alt="{esc(alt)}"><figcaption>{esc(caption)}</figcaption></figure>'

CSS="""
:root{--ink:#102d34;--muted:#486268;--teal:#086c67;--line:#c9d6d5;--paper:#fffefb;--bg:#e8eeeb;--accent:#9b5526}*{box-sizing:border-box}html{background:var(--bg);scroll-behavior:smooth}body{margin:0;color:var(--ink);font:15px/1.62 'Microsoft YaHei','Noto Sans CJK SC','PingFang SC',Arial,sans-serif}main{max-width:878px;margin:24px auto}.sheet{background:var(--paper);margin:0 0 24px;padding:34px 48px 25px;display:flex;flex-direction:column;min-height:1050px}.top,footer{display:flex;justify-content:space-between;gap:8px;color:var(--muted);font-size:11px;letter-spacing:.05em}.top{border-bottom:2px solid var(--ink);padding-bottom:8px}.body{flex:1}.cat{font-size:12px;letter-spacing:.14em;color:var(--teal);font-weight:700;margin:17px 0 4px}.num{color:var(--accent);margin-right:14px}h1,h2,h3,p,figure{margin:0}h1{font-size:43px;line-height:1.22;letter-spacing:-.04em;margin:12px 0}h2{font-size:29px;line-height:1.3;letter-spacing:-.025em;margin:3px 0 7px}h3{font-size:17px;line-height:1.4;margin:13px 0 3px}p{margin:4px 0 9px}p,td{overflow-wrap:break-word}.lede{font-size:16px;color:var(--muted)}.cover .lede{font-size:18px;max-width:640px}.intro{padding:5px 0 9px}.method{font-size:14px;color:var(--muted)}.finding{background:#edf4f0;border-left:4px solid var(--teal);padding:10px 15px;margin:12px 0}.finding b{color:#12554f}figure{margin:10px 0 8px}figure img{display:block;width:100%;height:320px;object-fit:contain;border:1px solid #d8e2dd;background:white}figcaption{color:var(--muted);font-size:12px;line-height:1.55;margin-top:6px}.instructions{display:grid;grid-template-columns:1fr 1fr;gap:18px}.instructions h3{font-size:15px}.instructions p{font-size:14px}.sources{font-size:12px;color:var(--muted);border-top:1px solid var(--line);padding-top:6px;margin:9px 0 4px}.sources a{margin-right:12px}.sourcepath{font-family:Consolas,monospace;font-size:12px}a{color:var(--teal);text-underline-offset:3px}.page-index{font-variant-numeric:tabular-nums;white-space:nowrap}footer{margin-top:14px;border-top:1px solid var(--line);padding-top:8px}.cover .top{border-bottom:3px solid var(--ink)}.cover-list{margin:13px 0}.row{display:grid;grid-template-columns:43px 1fr 135px;align-items:center;gap:9px;padding:12px 1px;border-top:1px solid var(--line)}.row:last-child{border-bottom:1px solid var(--line)}.pageno{font:22px/1.1 Georgia,serif;color:#93704f}.row a{color:var(--ink);text-decoration:none;font-weight:700;font-size:16px}.row small{display:block;color:var(--muted);font-size:12px}.tag{text-align:right;color:var(--teal);font-size:13px}.how{display:grid;grid-template-columns:1fr 1fr;gap:15px}.how section{border-top:2px solid #577f79;padding-top:6px}.how h3{margin:0 0 4px}.how p{font-size:14px}.closing{font-size:12px;color:var(--muted);margin-top:12px}.note{font-size:13px;color:var(--muted)}.cover .finding{margin:19px 0}.cover .sources{margin-top:16px}.sheet:target{outline:3px solid #88bdb0}
@media(max-width:650px){main{margin:0}.sheet{padding:20px 15px;min-height:auto;margin-bottom:8px}h1{font-size:32px}h2{font-size:24px}.cover .lede{font-size:15px}.instructions,.how{grid-template-columns:1fr;gap:0}.row{grid-template-columns:28px 1fr}.tag{display:none}figure img{height:auto;max-height:300px}.page-index{font-size:10px}}
@page{size:A4;margin:13mm 15mm 12mm}
@media print{html,body{background:#fff}body{font-size:10.5pt;line-height:1.53}main{margin:0;max-width:none}.sheet{background:#fff;margin:0;padding:0;min-height:269mm;break-after:page}.sheet:last-child{break-after:auto}.top,footer{font-size:8pt}.cat{font-size:9pt;margin:10px 0 4px}h1{font-size:32pt}h2{font-size:21pt}.lede{font-size:11pt}.cover .lede{font-size:13.2pt}h3{font-size:12pt;margin-top:9px}.method,.instructions p{font-size:10pt}.finding{margin:8px 0;padding:7px 12px}figure{margin:6px 0}figure img{height:87mm}.atlas-map figure img{height:96mm}figcaption,.sources,.sourcepath,.closing{font-size:8.3pt}p{margin:3px 0 6px}.instructions h3{font-size:11pt}.top{padding-bottom:6px}.sources{margin:8px 0 2px}.row{padding:10px 0}.cover-list{margin:12px 0 16px}.row a{font-size:12.4pt}.row small,.tag{font-size:9.3pt}.how h3{font-size:12pt}.how p{font-size:10pt}.cover .finding{margin:13px 0}.sheet:target{outline:0}footer{padding-top:6px;margin-top:8px}*{-webkit-print-color-adjust:exact;print-color-adjust:exact}}
"""

CHECKS={
 'jet':'把线性和非线性模式都从相同的初始波出发，第 14 天的扰动能量分别约为 615 和 539 m²/s²。波长选择预测的是早期阶段，随着扰动增强，波与波之间会交换能量。',
 'enso':'物理上合理的前兆也需要对照。在另做的 300 个共同起报月上，向海温加气压模型提供赤道暖水体积，六个月 RMSE 从 0.644 变成 0.646°C。该扩展的样本时段和模型与上图不同。',
 'ice':'固定太阳常数为 1,331 W/m²，沿同一条平衡曲线能找到五个平均温度不同的解，其中三个对模式允许的微扰稳定。从一个初值一路积分，很容易错过其他平衡。',
 'atlantic':'验证窗向前移动也能检验稳健性。若只在 1948–1982 年训练，留出 1983–2012 年，双点重建与全场指数的相关为 0.874。它描述的是大尺度型态，用完整场投影仍可重建更多空间变化。',
 'typhoon':'与先前 GCM 的美莎克个例接起来看。2020 年 9 月 1 日 00 UTC 起报，综合模型的 48 小时路径误差约 653 km，匀速外推约 904 km。即使跑赢对照，单场台风仍会出现相当大的偏差。'
}

def page(num,id,category,heading,lead,method,source,alt,caption,finding,lim,nextstep,links,run,extra=''):
    src=''.join(f'<a href="{esc(url)}">{esc(title)}</a>' for title,url in links)
    return f'''<section class="sheet {extra}" id="{id}" aria-labelledby="h-{id}">
<div class="top"><span>大气科学　/　实验导览</span><span class="page-index">研究问题 {num-1:02d}　·　{esc(category)}</span></div>
<div class="body"><div class="cat"><span class="num">0{num-1} / 05</span>{esc(category)}</div><h2 id="h-{id}">{esc(heading)}</h2><p class="lede">{esc(lead)}</p>
<h3>怎么比较</h3><p class="method">{esc(method)}</p>
{visual(source,alt,caption)}
<div class="finding"><b>实验读数　</b>{esc(finding)}</div>
<h3>再做一个检验</h3><p class="method">{esc(CHECKS[id])}</p>
<div class="instructions"><section><h3>结论的边界</h3><p>{esc(lim)}</p></section><section><h3>你可以继续检验</h3><p>{esc(nextstep)}</p></section></div>
<div class="sources">在线阅读　{src}</div><div class="sourcepath">项目入口　{esc(run)}</div></div>
<footer><span>大气科研实验集　·　2026 年 12 月</span><span>{num} / 6</span></footer></section>'''

def cover():
    entries=[
        ('jet','上下两层风速差，能养大哪一波扰动？','理想化两层准地转模式、线性增长与非线性积分','动力学 / 微分方程'),
        ('enso','提前半年预测 ENSO，多看气压有用吗？','真实月度指数、逐月回报、基线与不确定性','季节预测 / 时间序列'),
        ('ice','太阳恢复原先的亮度，冰封地球会解冻吗？','纬向能量平衡、稳定平衡与气候转折','气候物理 / 非线性'),
        ('atlantic','两个位置的高度，能读出北大西洋环流吗？','冬季高空场、主成分和跨时段空间重建','线性代数 / 气候诊断'),
        ('typhoon','只看台风走过的路，能预判它接下来去哪吗？','历史最佳路径、气候基线与轨迹误差','天气预报 / 验证')]
    rows=''.join(f'<div class="row"><span class="pageno">{i:02d}</span><div><a href="#{k}">{esc(q)}</a><small>{esc(sub)}</small></div><span class="tag">{esc(tag)}</span></div>' for i,(k,q,sub,tag) in enumerate(entries,1))
    return f'''<section class="sheet cover" id="start" aria-labelledby="main-title"><div class="top"><span>ATMOSPHERIC SCIENCE　/　实验导览</span><span>2026 年 12 月</span></div>
<div class="body"><div class="cat">五个项目　·　五种检验方式</div><h1 id="main-title">从运行模型，走到检验一个问题</h1><p class="lede">同一条看似清楚的曲线，有时来自动力学规律，有时只是参考模型太弱。这五个实验分别用独立解法、留出年份或物理对照来区分。</p>
<div class="finding"><b>接上你的 GCM 项目　</b>优先看两层大气的斜压不稳定。它把“模型里出现了波”推进到“我能从方程预测哪种波增长最快，再用另一种办法检验”。如果你想练与量化研究共通的预测验证方法，从 ENSO 开始。</div>
<h3>选择你要回答的问题</h3><div class="cover-list">{rows}</div>
<div class="how"><section><h3>第一次打开项目</h3><p>先沿图读出自变量、结果指标和基线。找到一个可以改变的参数，动手前写下你预计哪条曲线会变、朝哪个方向变。</p></section><section><h3>准备向教授介绍</h3><p>带上一张主图，并回答三个问题：你改动了什么，怎样确保对照公平，哪一条结论还不能从数据中推出。</p></section></div>
<p class="closing">本册嵌入五组实际实验图。源码、原始快照或模型参数、完整分数表和检验方法见各项目文件夹。理想化实验的临界值与增长率不应直接用作真实地球或业务预报指标。</p>
</div><footer><span>大气科研实验集　·　选题与结果</span><span>1 / 6</span></footer></section>'''

def chapters():
    out=[]
    out.append(page(2,'jet','中纬度动力学','上下两层风速差，能养大哪一波扰动？',
       '把中纬度大气简化成两层。给上层更强的西风，问什么尺度的波会增长，以及线性理论能维持多久。',
       '在 β 平面上求每种波长对应的指数增长率，以两层位涡方程积分核对；再让七组初始波共同演化，对比含有和关掉非线性平流的两个模式。',
       'jet/results/dispersion.svg','不同上下层风速差下的波长和振幅指数增长率曲线。',
       '图 1　横轴是东西方向的波长，纵轴是振幅增长率。某条线的峰值表示该风速差下增长最快的尺度。',
       '上层 27 m/s、下层 3 m/s 时，最不稳定波长约 5,720 km，振幅增至 e 倍需 2.38 天。风速差降到 12 m/s 后，所有正常模态都无指数增长，某些初始组合的能量仍能在三天内暂时放大约 4.28 倍。',
       '两层、干燥、固定均匀背景风和周期边界限定了这个数值。2.38 天是振幅 e 倍时间，与能量翻倍时间不同。',
       '固定初始能量，把扰动放在最快增长的波长与较短波长上，比较第 3 天和第 14 天。哪一种情况下波与波之间的相互作用最先显现？',
       [('Oxford 双层流体教程','https://www.physics.ox.ac.uk/research/group/geophysical-and-astrophysical-fluid-dynamics/tutorials/1/1-5'),('MIT 斜压不稳定实验讲义','https://ocw.mit.edu/courses/12-804-large-scale-flow-dynamics-lab-fall-2009/00a81addc373dafd6a6c7f56de9a493f_MIT12_804F09_qg2.pdf')], 'jet/explorer.html　·　jet/README.md'))
    out.append(page(3,'enso','季节预测与时间序列','提前半年预测 ENSO，多看气压有用吗？',
       '用热带太平洋 Niño-3.4 区域海温距平衡量 ENSO。海温会持续一段时间；加入表示大气状态的南方涛动气压指数，能多预测多少？',
       '1991–2024 年共 408 个起报月。模型每月重新训练，只允许使用当时已知目标月份的样本。把“维持现状”、季节阻尼、仅海温和海温加气压放在完全相同的月份上检验。',
       'enso/results/lead-skill.svg','五种模型在一至十二个月时效的海温预报误差。',
       '图 2　均方根误差 RMSE 越低越好。选择较弱或较强的基线，会改变对同一条预测曲线的评价。',
       '提前六个月，持续性、仅海温和海温加气压的 RMSE 依次为 0.943、0.675 和 0.670°C。气压带来的增益只有 0.006°C，连续三年成块重采样的 95% 区间跨过零。',
       '起报月指最后已发布的海温归属月，气压多滞后一个月。使用现行修订的历史资料，未重建业务预报当时实际收到的版本。',
       '把所有验证目标固定为 11 月，对比同一年 2、5、8 月起报的结果。不要只挑强厄尔尼诺年份，也检查新增信息是否减少了普通年份的误差。',
       [('Project Pythia 海温指数教程','https://foundations.projectpythia.org/core/xarray/enso-xarray/'),('NOAA 海温原始月表','https://psl.noaa.gov/data/correlation/nina34.anom.data')], 'enso/README.md　·　enso/heat/README.md'))
    out.append(page(4,'ice','气候反馈与多重平衡','太阳恢复原先的亮度，冰封地球会解冻吗？',
       '冰面反射更多阳光，受热减少，又有利于结冰。这个反馈是否会使最终状态依赖行星过去经历过什么？',
       '一维纬向能量平衡模式含冰雪反照率反馈和南北热输送。沿平衡解曲线改变太阳常数，跟踪稳定与不稳定分支，再用独立的勒让德谱方法复核临界位置。',
       'ice/bifurcation.svg','全球平均温度随太阳常数变化的稳定及不稳定分支，右侧放大暖态附近的转折。',
       '图 3　实线标出稳定平衡，虚线标出会随微小扰动离开的平衡。右图放大暖态附近的小冰盖转折。',
       '基准 90 格计算中，部分冰封分支通向全球冰封的主要阈值约 1,293 W/m²，雪球开始脱离寒冷分支约需 1,760 W/m²，相隔约 467 W/m²。暖态附近还有两个较小转折，不能把首次跳变一律当作全球结冰。',
       '这里改变的是大气顶太阳常数；模式的年平均、冰面反照率和简化热输送都会改变阈值。数值不能作为古地球实际冻结或解冻的临界辐照。',
       '固定太阳常数，比较同样总量的降温施加在赤道与极地的结果。哪些区域的降温更容易将温暖平衡推入全球冰封？',
       [('Brian Rose 雪球地球在线实验','https://brian-rose.github.io/ClimateLaboratoryBook/courseware/advanced-snowball-earth/'),('North 能量平衡模型论文','https://journals.ametsoc.org/view/journals/atsc/32/11/1520-0469_1975_032_2033_toebcm_2_0_co_2.xml')], 'ice/explore.ipynb　·　ice/review/README.md'))
    out.append(page(5,'atlantic','气候空间诊断','两个位置的高度，能读出北大西洋环流吗？',
       '北大西洋冬季的高空压力场常有南北相反的异常。若只保留冰岛与亚速尔群岛附近的两个格点，还能读出这个大尺度摆动吗？',
       '在 1948–1992 年的冬季 500 hPa 高度场上提取第一经验正交函数，也就是占方差最大的空间型；用同期两个格点拟合其强度，再冻结模型，在 1993–2012 年的 20 个冬季检验。',
       'atlantic/results/atlantic.svg','冬季北大西洋高度异常的空间型和留出期两个格点重建的时间序列。',
       '图 4　上方地图的白圈是取样点。下方将同期两个格点重建的指数与使用完整场得到的投影比较。',
       '两点与全场指数的留出期相关为 0.893，相对训练期气候平均场，全区域高度异常重建的均方误差降低 30.5%。从计算目标中剔除距两站 750 km 以内的格点后，相关仍为 0.850。',
       '这是凭同一冬季的局地信息重建环流，不能据此宣称能提前预测下一个冬季。取样点是同一网格资料中的代理，检验集仅有 20 年。',
       '在训练年份内选两处新位置，然后只在从未参与选址的年份评分。比较“指数变化是否同步”和“整张空间图的误差”是否给出同一排序。',
       [('eofs 北大西洋振荡数值教程','https://ajdawson.github.io/eofs/examples/nao_standard.html'),('NOAA CPC 北大西洋振荡','https://www.cpc.ncep.noaa.gov/data/teledoc/nao.shtml')], 'atlantic/README.md　·　atlantic/results/metrics.json','atlas-map'))
    return out

def typhoon():
    # Writing the scientific sentence separately keeps the final chapter tied to its run.
    cfg=json.loads((HERE/'typhoon-page.json').read_text(encoding='utf-8'))
    return page(6,'typhoon','热带气旋路径预报',cfg['title'],cfg['lead'],cfg['method'],
                'typhoon/results/lead-error.svg',cfg['alt'],cfg['caption'],cfg['finding'],
                cfg['limit'],cfg['next'],cfg['refs'],cfg['entry'])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--draft',action='store_true',help='Render only the four chapters with results, for layout checking.')
    args=ap.parse_args(); pages=[cover(),*chapters()]
    if not args.draft: pages.append(typhoon())
    out=HERE/('layout-draft.html' if args.draft else 'atmosphere-research-guide.html')
    print_style='@media print{body{font-size:11pt;line-height:1.56}.method,.instructions p{font-size:10.6pt}.lede{font-size:11.6pt}.cover .lede{font-size:13.2pt}figure img{height:94mm}.atlas-map figure img{height:98mm}figcaption{font-size:8.7pt}.cover-list{margin-top:17px}.row{padding:13px 0}.how{margin-top:16px}.closing{margin-top:16px}}'
    out.write_text('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>从运行模型，走到检验一个问题 · 五个大气科研实验</title><style>'+CSS+print_style+'</style></head><body><main>'+''.join(pages)+'</main></body></html>',encoding='utf-8')
    print(out)
if __name__=='__main__':
    main()
