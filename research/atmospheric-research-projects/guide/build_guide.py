"""Build the reading guide from published numerical tables with portable, inline graphics."""
from pathlib import Path
from html import escape
import csv,json,math
root=Path(__file__).resolve().parents[1]
dest=root/"guide";dest.mkdir(exist_ok=True)
def svg(s,w=600,h=190):
    return f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">{s}</svg>'
def txt(x,y,s,size=14,col="#224451",anchor="start"):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{col}" font-size="{size}">{escape(str(s))}</text>'
def line_graph(xs,ys,labels,colors,unit,ylim):
    w,h=640,218;x=lambda i:55+i*530/(len(xs)-1);y=lambda v:155-118*v/ylim
    s=txt(5,16,unit,12)
    for v in (0,ylim/2,ylim):
        s+=f'<path d="M50 {y(v)} H600" stroke="#dce4e1"/>'+txt(45,y(v)+4,f"{v:g}",12,anchor="end")
    for i,l in enumerate(xs):s+=txt(x(i),177,l,13,anchor="middle")
    for k,(vals,label,col) in enumerate(zip(ys,labels,colors)):
        s+=f'<polyline points="{" ".join(f"{x(i)},{y(v)}" for i,v in enumerate(vals))}" fill="none" stroke="{col}" stroke-width="3.5"/>'
        for i,v in enumerate(vals):s+=f'<circle cx="{x(i)}" cy="{y(v)}" r="4" fill="{col}"/>'
        s+=f'<rect x="{70+k*236}" y="197" width="18" height="4" fill="{col}"/>'+txt(96+k*236,204,label,13)
    return svg(s,w,h)
def bars(labels,values,lim,unit):
    start=165;w=390
    s=""
    for i,(lab,v) in enumerate(zip(labels,values)):
        y=24+i*35;s+=txt(150,y+5,lab,14,anchor="end")+f'<rect x="{start}" y="{y-8}" width="{w*v/lim}" height="16" fill="{["#006e70","#cd7347","#708589","#b2beb7"][i%4]}"/>'+txt(start+w*v/lim+7,y+5,f"{v:.0f} {unit}",13)
    return svg(s,640,35*len(values)+10)
def link(u,t):return f'<a href="{u}">{t}</a>'
def pager(n,over,title,intro,body):
    return f'<section><aside>ATMOSPHERIC SCIENCE　 /　 实验手记　·　2026.12</aside><div class="counter">0{n}</div><h5>{over}</h5><h1>{title}</h1><p class="lead">{intro}</p>{body}<footer><span>学习用数值实验　/　公开资料与可复算脚本</span><b>{n} / 5</b></footer></section>'
def panel(head,body):return f'<div class="panel"><strong>{head}</strong><p>{body}</p></div>'
def small(s):return '<p class="small">'+s+'</p>'
def H(s):return '<h2>'+s+'</h2>'
def tab(headers,rows):
    return '<table><thead><tr>'+''.join('<th>'+x+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+x+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table>'
pages=[]
pages.append(pager(1,"从 GCM 出发","你能用什么证据检验一个模型？","先挑一个你想向导师回答的问题，再决定要读方程、看台风图，还是查台站档案。每条路线都有已经跑出的结果和可以推翻结论的对照。",H("三条阅读路线")+tab(["你想解释","先打开","带着这个问题看"],[
["中纬度天气系统为何长大","gcm/report.html","同一个波在不同网格上增长得一样快吗？"],
["九月的一次台风为何预报偏南","maysak/maysak-map.html","同一时刻，不同资料是否找到了同一种中心？"],
["南京的夏夜发生了什么","nanjing/nanjing_heat.ipynb","平均日较差下降，暖夜计数一定上升吗？"]])+H("如果只有一个下午")+panel("第一小时　跟随美莎克","在离线地图中对齐 0、24、48 小时。写下格点大小会造成多少定位偏差，再打开模式积分对照。")+panel("第二小时　只改一个假设","在 maysak/maysak_lab.ipynb 中改变引导气流的环带或垂直范围。改动前先写预测，改完记录结果。")+panel("第三小时　准备一次研究汇报","一张图交代现象，一张对照图排除一种解释，最后写出哪种结论需要新样本。预报方向可接 forecast 和 cones；算法方向可接 waves 或 teleconnection。")+small("全包根目录 README.md 有完整索引和运行命令。代码、数据及运行记录按实验分开。")))
pages.append(pager(2,"01　动力学","找到一个增长的波，只是第一步","把扰动种进你自己的球面多层动力核心。背景急流在离散方程里满足平衡，因此可以用无扰动积分测出数值噪声。",H("同一个波与增长最快的波，是两个问题")+line_graph(["T12","T16","T20","T24","T32","T40","T48"],[[8,11,14,17,23,29,34]],["无耗散，5 层的最快波数"],["#006e70"],"纬向波数",36)+small("整数波数表示绕一圈能排下多少个波。数越大，沿纬圈的波长越短。图来自同一背景、不同水平截断的逐波数扫描。")+H("怎样检验这个结果")+panel("固定扰动再加密","用纬向波数 5 和五个垂直层，T12/T16/T20/T24 的振幅增长率分别是 0.696、0.693、0.681、0.678 天⁻¹。T16 的弱扰动约 24 小时翻倍。")+panel("给耗散一个固定的物理尺度","若在总波数 20 处固定每天 1 次的振幅衰减，T20 到 T48 的最快纬向波数均为 8。耗散约束会改变偏好的短波尺度。其取值仍需要物理依据。")+small("模型是自行构造的理想干急流。短波位置由这套离散与耗散共同决定，不能直接外推为地球大气的普遍最不稳定波长。在线配读可看 "+link("https://weathertank.mit.edu/links/projects/general-circulation-an-introduction/general-circulation-tank-eddies","MIT Weather in a Tank 的斜压涡实验")+"。")))
pages.append(pager(3,"02　天气个例与业务验证","为什么不能给这次低压中心硬打分？","同一条最佳路径既可评估格点涡度峰，也可评估业务台风中心。评分前要说明算法究竟定位了什么。",H("美莎克　2020 年 9 月 1 日 00 UTC 起报")+bars(["JMA 当年业务路径","统计组合回报","GCM 环带引导轨迹","GCM 旋转极大格点"],[145,653,894,1075],1300,"km")+small("均为同一 48 小时时刻距最佳中心的位置偏差。四条记录的起报资料和中心定义不同。GCM 直接初值的压力中心判据在起点就未通过，故无对应气压路径分数。")+H("把结论放回全年")+line_graph(["24 h","48 h","72 h","96 h","120 h"],[[74.1,119.1,176,213.7,266.7],[184.7,408.3,586.7,724.2,927.5]],["JMA 业务","统计组合"],["#006e70","#cd7347"],"2020 平均误差（km）",1000)+small("同次起报、相同时效与风暴共 645 条。五个时效的例数为 257、175、113、66、34。越长时效的风暴样本越少，不能把五点当作同一批案例。")+panel("预测区间的另一个陷阱","在另一个 2010–2022 年的统计回报试验中，72 小时可做到约三分之二覆盖，但同次起报四个时效全部落圆的比例只有 47.15%。覆盖的是中心，各时效的圆也不是风雨影响范围。")+small("业务数字见 "+link("https://www.jma.go.jp/jma/jma-eng/jma-center/rsmc-hp-pub-eg/AnnualReport/2020/Text/Text2020.pdf#page=67","JMA 年报附录 3")+"。方法和跨年度结果见 forecast/multiyear。")))
pages.append(pager(4,"03　观测与统计","南京夏季：先查站史，再画趋势线","南京小教场旧址 1956–2007 年的 52 个夏季都有完整的 92 天最高、最低气温。两种常见问题在这段记录里给出了不同强度的证据。",H("同一组日值，两种问题")+tab(["问题","结果","如何解释"],[["夏季平均日较差是否缩小","−0.211 °C/十年","95% 区间为 −0.360 至 −0.066 °C/十年"],["暖夜天数是否比高温日增加得快","差 +0.53 天/十年","95% 区间 −1.15 至 +2.28，方向难以区分"]])+small("暖夜采用日最低气温 ≥25°C，高温日采用最高气温 ≥35°C。区间由五年移动块残差重采样给出。迁址前的单站结果不可解释为整个南京热岛的因果效应。")+H("如果想预测今夏，而非解释过去")+tab(["4 月 1 日加入前冬 Niño-3.4","28 个夏季的 RMSE 改善","95% 区间（天）"],[["南京暖夜","−0.234 天","−0.668 至 +0.218"],["南京高温日","+0.480 天","−0.119 至 +1.324"],["合肥暖夜","−0.965 天","−2.057 至 +0.012"],["合肥高温日","−0.297 天","−1.157 至 +0.548"]])+small("逐年只用此前完整夏季估计气候趋势，比较加海温前后的预报。正值代表误差下降。四个区间均包含零。热带海温可能有物理作用，仍需要证明它能改善这个地点、这个时效的具体预测。")+panel("适合自己做的练习","把缺测日当成未发生，会怎样改变事件频率？在南京笔记本查看 2022 年的记录，只能得到高温日数的部分识别区间 22–72 天。")+small(link("https://www.ncei.noaa.gov/pub/data/ghcn/daily/all/CHM00058238.dly","NOAA 站点日值")+"　·　"+link("https://js.weather.com.cn/gywm/101190101.shtml","南京市气象局站史")+"　·　"+link("https://psl.noaa.gov/data/correlation/nina34.anom.data","NOAA 海温指数")+"。")))
pages.append(pager(5,"04　从观测里找波","热带对流向东传播的信号有多强？","对五年逐日向外长波辐射（OLR）做经度与时间的二维傅里叶变换。比较东传与西传功率，先用人工平面波检验符号，再看真实卫星资料。",H("先分离赤道两侧的对称成分")+tab(["波数与频率的预设区域","东传 / 西传功率","对经度分别随机错时后的中位数"],[["MJO 尺度，赤道对称","2.722","0.987"],["Kelvin 尺度，赤道对称","1.201","1.000"],["Kelvin 尺度，赤道反对称","0.739","—"]])+small("覆盖 2000–2004 年、15°S–15°N 的 1,827 天。随机错时破坏经度间的相位配合，用来检验传播信号是否依赖这种配合。五年样本和频带平均功率都不能给单个云团判定波型。")+H("从原理到动手")+panel("看一幅经度—时间图","打开 waves/outputs/hovmoller.svg。向东移动的低 OLR 条带意味着有组织的高云或对流信号在传播。一条带状结构可包含多种波动。")+panel("尝试推翻自己的解释","改变时窗、频带或赤道奇偶对称性；用镜像波或经度时移作对照。若优势方向反转，先记录计算定义，随后再讨论理论。")+H("走向一份可独立完成的作品")+small("代码若由 AI 协助生成，在对外汇报前建议自己独立复现一个主图、解释一个失败判据、并用一个新案例复核。实验包保留原始资料来源、结果表、测试以及数值和统计局限。")+small(link("https://www.ncl.ucar.edu/Applications/space_time.shtml","NCAR Wheeler–Kiladis 在线实作")+"　·　"+link("https://psl.noaa.gov/data/gridded/data.interp_OLR.html","NOAA OLR 资料")+"　·　"+link("https://sunmoumou1.github.io/PlaSiC/tutorial/","PlaSiC 在线教程")+"。")))
css='''@page{size:A4;margin:0}*{box-sizing:border-box}body{margin:0;background:#edeeda;color:#173945;font:11pt/1.55 "Microsoft YaHei","Noto Sans CJK SC",sans-serif}section{width:210mm;height:296mm;background:#fffdf8;margin:8px auto;padding:16mm 17mm 18mm;position:relative;break-after:page;overflow:hidden}section:last-child{break-after:auto}aside{color:#32655f;font-size:8.5pt;letter-spacing:.14em;font-weight:700;border-bottom:1px solid #bdd0c9;padding-bottom:7px}.counter{position:absolute;right:17mm;top:21mm;color:#d9e7df;font:700 37pt/1 Georgia}h5{color:#a95735;letter-spacing:.15em;margin:12mm 0 2mm}h1{font-size:24pt;line-height:1.35;margin:0 0 4mm;max-width:155mm}p{margin:2mm 0}.lead{font-size:12pt;line-height:1.65;color:#3b555b;margin-bottom:5mm}h2{font-size:13.4pt;margin:5mm 0 2mm;color:#00645e}.panel{border-left:3px solid #63a79b;background:#eef4ef;padding:2.6mm 4mm;margin:2.7mm 0}.panel strong{font-size:11pt}.panel p{font-size:10.2pt;margin:1mm 0}table{width:100%;border-collapse:collapse;font-size:9.7pt}td,th{border-bottom:1px solid #cddad5;text-align:left;padding:2.5mm 2mm}th{background:#eef3ed;color:#245650}svg{display:block;width:100%;max-height:43mm;font-family:"Microsoft YaHei",sans-serif}p.small{color:#49636b;font-size:9.3pt;line-height:1.62}footer{position:absolute;bottom:10mm;left:17mm;right:17mm;border-top:1px solid #cddad5;padding-top:2mm;color:#52716e;font-size:8pt;display:flex;justify-content:space-between}a{color:#00685d} @media print{body{background:white}section{margin:0}}'''
(dest/"research-guide.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>从 GCM 出发 · 数值实验与观测手记</title><style>'+css+'</style>'+''.join(pages)+'</html>',encoding="utf-8")
