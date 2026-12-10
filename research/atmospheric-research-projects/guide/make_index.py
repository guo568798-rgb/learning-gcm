"""Build a compact, offline, filterable project catalogue for the extracted archive."""
import json,html
from pathlib import Path
root=Path(__file__).resolve().parents[1]
items=[
("动力学","GCM 斜压波","gcm/report.html","比较切线特征模态与自己模式中的非线性增长，并追问短波是否收敛。","看图 15 分钟","https://weathertank.mit.edu/links/projects/general-circulation-an-introduction/general-circulation-tank-eddies"),
("动力学","同一个物理尺度的耗散","gcm/transfer/report.html","把耗散固定在相同总波数，再比较网格加密前后的增长峰。","深入 2 小时",""),
("动力学","风温误差最容易怎样放大？","optimal/report.html","用奇异值找 12 小时最优扰动，亲自分清能量倍率与振幅倍率。","深入 2 小时",""),
("动力学","局地加热如何改变热带环流？","gill/outputs/gill_explorer.html","调节热源宽度、纬度和阻尼，观察风、位势与两侧响应。","看图 15 分钟","https://climate.usu.edu/people/yoshi/teaching/psc6125/part2/6_2-MG_response/"),
("动力学","只看赤道风能反推热源吗？","gill/inverse/README.md","在合成观测中比较赤道单变量与多地点风、位势对参数的可辨识度。","动手 1 小时",""),
("天气","台风美莎克在哪里？","maysak/maysak-map.html","切换 42 个场景，比较格点上的最大旋转、折算气压低点和最佳路径。","看图 15 分钟","https://weatherbench2.readthedocs.io/en/latest/data-guide.html"),
("天气","改变气压能救回路径吗？","maysak/balanced/report.html","把气压和风分开加入初值。低压维持多久？中心消失时该怎么评分？","深入 2 小时",""),
("天气","同一个涡旋为什么会漏检？","scale/sampling/README.md","比较不同分辨率、涡旋半宽与绝对气压阈值，分清检出率与定位误差。","动手 1 小时",""),
("天气","真实气象厅预报与历史回报","forecast/multiyear/README.md","同起报及验证点配对，再看只知道年报汇总时还能判断什么。","动手 1 小时","https://www.jma.go.jp/jma/jma-eng/jma-center/rsmc-hp-pub-eg/annualreport.html"),
("天气","路径误差圈怎样校准？","cones/tutorial.ipynb","把整场台风留出，检验单时效覆盖率与联合覆盖率。","动手 1 小时",""),
("天气","方向信息对概率预报有用吗？","ensemble/README.md","用沿轨、横轨误差构造历史类比集合，并与随机方向的盲测结果比较。","深入 2 小时",""),
("天气","48 小时台风位置的概率评分","energy48/README.md","保持集合成员的径向误差不变，研究其方向能否改善留出风暴的能量分数。","动手 1 小时",""),
("天气","抬升南京的一团空气","sounding/nanjing_parcel.ipynb","从实测南京探空计算浮力，比较两种气块和缺测处理。","动手 1 小时","https://unidata.github.io/MetPy/latest/examples/calculations/Sounding_Calculations.html"),
("气候与观测","南京暖夜和热日","nanjing/nanjing_heat.ipynb","识别迁站、原始记录质量标记和缺测，再检验趋势。","动手 1 小时","https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme.txt"),
("气候与观测","前冬海温能预测南京夏季吗？","teleconnection/explorer.html","逐年比较两站、不同温度阈值和不同基线。","看图 15 分钟",""),
("气候与观测","提前两周的暖夜概率","subseasonal/README.md","将远程 MJO 信号与当时可获得的当地信息放在同样的预报条件下。","深入 2 小时",""),
("气候与观测","热带对流的东西传播","waves/tropical_waves.ipynb","从五年卫星 OLR 重建波数—频率谱，检查你对传播方向的判断。","动手 1 小时","https://www.ncl.ucar.edu/Applications/space_time.shtml"),
("气候与观测","从一条观测谱脊估计波速","waves/dispersion/README.md","逐年留出并与固定波速比较，再用合成反例检验解释是否唯一。","深入 2 小时",""),
("气候与观测","新加坡五十年高空风","qbo/explorer.html","看风向相位如何由高层传往低层，再辨别线性与非线性预报基线。","看图 15 分钟","https://www.atmohub.kit.edu/english/807.php"),
("气候与观测","火山喷发后的分层温度","volcano/tutorial.ipynb","把气溶胶、地表与卫星分层气温放在同一时间轴，并引入对照年份。","动手 1 小时","https://data.giss.nasa.gov/modelforce/strataer/original_GISS_data/"),
("自测与复核","独立科学计算挑战","challenge/README.md","在真实个例与边界条件上修改代码，用公开测试检查自己的理解。","动手 1 小时",""),
("自测与复核","需要多少个新夏季才看得见技巧？","power/README.md","用历史配对误差规划独立验证集，检验功效与假阳性率。","动手 1 小时",""),
("自测与复核","观测与统计审计","audit/observations/README.md","从输入独立复算三项主结果，并检查上游指标是否真正实时。","深入 2 小时",""),
("自测与复核","动力学数值审计","audit/dynamics/README.md","核对扰动能量、谱投影、二维相互作用及模态诊断。","深入 2 小时","")]
def main():
    cards=[]
    for group,title,path,body,time,url in items:
        if not (root/path).is_file():continue
        ext=f'<a class="source" href="{html.escape(url)}">在线资料 ↗</a>' if url else ''
        cards.append(f'<article data-group="{group}" data-time="{time}"><small>{group}　·　{time}</small><h2><a href="{path}">{title}</a></h2><p>{body}</p><div><a href="{path}">打开实验 →</a>　{ext}</div></article>')
    css='''*{box-sizing:border-box}body{margin:0;background:#f7f6ef;color:#193e42;font:16px/1.58 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1160px;margin:auto;padding:24px}header{border-top:7px solid #176b66;padding:25px 0 18px;border-bottom:1px solid #bacdc5}h1{font-size:clamp(26px,5vw,45px);line-height:1.16;margin:8px 0 12px}header p{max-width:785px}.eyebrow,small{color:#587269;font-weight:650}.eyebrow{letter-spacing:.13em;font-size:12px}.filters{margin:18px 0;padding:14px 16px;background:#e6eee7;border-radius:7px}select{font:inherit;padding:4px 8px;border:1px solid #8da89d;border-radius:4px;background:white;color:#193e42}label{display:inline-block;margin-right:18px}#count{color:#41665f;font-size:14px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,280px),1fr));gap:13px}article{border:1px solid #ccd9d0;border-radius:6px;background:#fffefa;padding:17px;display:flex;flex-direction:column}article[hidden]{display:none}article p{flex:1;margin:0 0 16px}h2{font-size:19px;line-height:1.42;margin:8px 0}a{color:#006a62}h2 a{color:#183e42;text-decoration:none}.source{font-size:14px;color:#75513e}footer{margin:26px 0;font-size:14px;color:#54716b}'''
    opts=lambda arr:"".join(f'<option>{v}</option>' for v in arr)
    result=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>大气研究实作目录</title><style>{css}</style><main><header><div class="eyebrow">ATMOSPHERIC SCIENCE　/　研究实作目录</div><h1>先挑一个你想回答的问题。</h1><p>如果你想接着原 GCM 做研究，选动力学；如果你想把结果拿给老师讨论，南京探空、美莎克和新加坡 QBO 都有可追溯的实际观测。下面的时间是阅读或完成首个练习的估计。</p><a href="guide/research-guide.pdf">读八页导读</a>　 <a href="guide/mentor-brief.md">五分钟汇报提纲</a>　 <a href="README.md">复现环境与说明</a></header><div class="filters"><label>研究方向 <select id="grp">{opts(["全部方向","动力学","天气","气候与观测","自测与复核"])}</select></label><label>投入方式 <select id="hrs">{opts(["全部方式","看图 15 分钟","动手 1 小时","深入 2 小时"])}</select></label><span id="count" aria-live="polite"></span></div><div class="grid">{''.join(cards)}</div><footer>网页在完整解压的项目包里离线可用。笔记本可用 Jupyter 或 VS Code 打开。标“在线资料”的链接需要联网。</footer></main><script>const g=document.querySelector("#grp"),t=document.querySelector("#hrs"),c=document.querySelector("#count"),all=Array.from(document.querySelectorAll("article"));function redraw(){{let n=0;for(let a of all){{a.hidden=!(g.selectedIndex===0||a.dataset.group===g.value)||!(t.selectedIndex===0||a.dataset.time===t.value);if(!a.hidden)n++}}c.textContent=n+" 个入口"}}g.onchange=redraw;t.onchange=redraw;redraw();</script></html>'''
    (root/"START.html").write_text(result,encoding="utf-8");print(len(cards),"project and audit entries")
if __name__=="__main__":main()
