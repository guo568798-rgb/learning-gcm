"""Build an offline, self-contained prediction explorer from archived forecasts."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
FIELDS=("year","winter_djf_c","n_train","observed_days","climatology","trend","djf","trend_djf")

def main():
    with (ROOT/"results"/"forecasts.csv").open(encoding="utf-8") as f:
        rows=[r for r in csv.DictReader(f) if r["setting"]=="common_expanding"]
    groups={}
    for r in rows:
        groups.setdefault(r["station"]+"_"+r["target"],[]).append([float(r[k]) for k in FIELDS])
    # Keep full precision to reproduce the CSV score; no hosted scripts or fonts.
    body=r"""<!doctype html><html lang="zh-CN"><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>逐年查验 · 初夏之前的预测</title>
<style>*{box-sizing:border-box}body{font:16px/1.55 system-ui,"Microsoft YaHei",sans-serif;color:#23342e;background:#f5f6f0;margin:auto;max-width:980px;padding:24px}h1{font-size:clamp(23px,4vw,34px);margin:2px 0 6px}.hint{color:#4d6058;margin:0 0 20px}header,.card{background:#fff;border:1px solid #d9e1d7;border-radius:12px;padding:18px;margin-bottom:14px}.controls{display:flex;gap:14px;flex-wrap:wrap}label{font-weight:600}select{font:inherit;margin:3px 0;padding:4px 6px;border:1px solid #87988f;border-radius:4px;color:#23342e;background:white}#metrics{display:flex;gap:8px;flex-wrap:wrap}#metrics span{background:#edf3ee;padding:5px 10px;border-radius:4px}#graphic{width:100%;height:auto;display:block}table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:right;padding:4px 7px;border-bottom:1px solid #e4e9e1}th:first-child,td:first-child{text-align:left}.tablewrap{overflow:auto;max-height:390px}caption{text-align:left;color:#4e6058;padding:4px 0 9px}details summary{cursor:pointer;font-weight:650}.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:14px}.dot{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:4px}svg text{font:12px system-ui,sans-serif;fill:#344b40}.selected{font-weight:700;background:#edf3ee}button{font:inherit;color:inherit;background:transparent;border:0;cursor:pointer;text-decoration:underline}#detail{border-left:3px solid #1c776b;padding:4px 10px;margin:12px 0}footer{font-size:13px;color:#50655a}</style>
<header><div style="color:#247163;font-weight:650">逐年回报实验</div><h1>四月的海温信息，能帮我们预报几个高温日？</h1><p class="hint">切换站点、温度阈值和历史基线。所有预测都来自验证年份之前的训练资料。</p>
<div class="controls"><label>站点<br><select id="site"><option value="nanjing">南京旧址</option><option value="hefei">合肥</option></select></label>
<label>夏季指标<br><select id="metric"><option value="hot_days">高温日 ≥35°C</option><option value="warm_nights">暖夜 ≥25°C</option><option value="day_ge_33">昼温 ≥33°C</option><option value="day_ge_37">昼温 ≥37°C</option><option value="night_ge_24">夜温 ≥24°C</option><option value="night_ge_26">夜温 ≥26°C</option></select></label>
<label>对照模型<br><select id="base"><option value="5">历史线性趋势</option><option value="4">历史均值</option></select></label>
<label>核查年份<br><select id="yr"></select></label></div></header>
<section class="card"><div id="metrics" aria-live="polite"></div><div class="legend" style="margin:14px 0 0"><span><i class="dot" style="background:#253c4b"></i>台站实测</span><span><i class="dot" style="background:#b0734e"></i>对照模型</span><span><i class="dot" style="background:#008578"></i>同一对照加入海温</span></div>
<svg id="graphic" viewBox="0 0 850 255" role="img" aria-label="1980到2007逐年观测及两种预测总天数"></svg>
<p id="detail" aria-live="polite"></p><p class="hint" style="margin:0;font-size:14px">改善 = 对照 RMSE − 对照加入海温的 RMSE。正值更好。切换基线会改变被比较的一对模型。主报告按趋势基线给出 4 年配对区组的不确定区间。</p></section>
<section class="card"><details><summary>查看 28 年的逐年资料</summary><div class="tablewrap"><table><caption>选择年份可在上图定位。海温单位为 °C，观测和预测单位为天。</caption><thead><tr><th>年</th><th>训练年数</th><th>前冬海温</th><th>实测</th><th>对照</th><th>加海温</th></tr></thead><tbody id="tab"></tbody></table></div></details></section>
<footer>南京在 2008 年迁站，本实验止于 2007 年。所有年份为事后资料回报，无法重建历年当时实际发布的资料版本。数据取自 NOAA GHCN-Daily 和 NOAA PSL。</footer>
<script type="application/json" id="records">DATAHERE</script>
<script>
"use strict";
const groups=JSON.parse(document.getElementById("records").textContent), by=id=>document.getElementById(id);
for(let i=1980;i<=2007;i++){const op=document.createElement("option");op.value=i;op.textContent=i;by("yr").append(op)}by("yr").value="1998";
const ns="http://www.w3.org/2000/svg";function el(tag,attrs,text){const x=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))x.setAttribute(k,String(v));if(text!==undefined)x.textContent=text;by("graphic").append(x);return x}
function render(){const data=groups[by("site").value+"_"+by("metric").value],baseline=Number(by("base").value),rich=baseline+2,year=Number(by("yr").value),sel=data.find(x=>x[0]===year);
const rmse=k=>Math.sqrt(data.reduce((s,r)=>s+(r[k]-r[3])**2,0)/data.length),fixed=v=>v.toFixed(2),a=rmse(baseline),b=rmse(rich);
by("metrics").replaceChildren();for(const v of ["28 个夏季","对照 RMSE "+fixed(a)+" 天","加海温 RMSE "+fixed(b)+" 天","改善 "+(a>b?"+":"")+fixed(a-b)+" 天"]){let sp=document.createElement("span");sp.textContent=v;by("metrics").append(sp)}
by("graphic").replaceChildren();const ymax=Math.max(10,Math.ceil(Math.max(...data.flatMap(r=>[r[3],r[baseline],r[rich]]))/10)*10),X=y=>47+(y-1980)/27*779,Y=v=>220-v/ymax*180;
for(let j=0;j<=4;j++){let v=ymax*j/4;el("line",{x1:47,x2:826,y1:Y(v),y2:Y(v),stroke:"#dde5dc"});el("text",{x:40,y:Y(v)+4,"text-anchor":"end"},String(v))}el("text",{x:13,y:20},"天");
for(const y of [1980,1985,1990,1995,2000,2007])el("text",{x:X(y),y:244,"text-anchor":"middle"},String(y));el("line",{x1:X(year),x2:X(year),y1:32,y2:220,stroke:"#a2b0a7","stroke-dasharray":"4 4"});
for(const [k,col] of [[3,"#253c4b"],[baseline,"#b0734e"],[rich,"#008578"]]){el("polyline",{points:data.map(r=>X(r[0])+","+Y(r[k])).join(" "),fill:"none",stroke:col,"stroke-width":k==3?2.2:1.8});el("circle",{cx:X(year),cy:Y(sel[k]),r:4,fill:col,stroke:"white"})}
by("detail").textContent=year+" 年使用 "+sel[2]+" 个历史夏季。前冬 Niño3.4 为 "+fixed(sel[1])+"°C。实测 "+sel[3]+" 天，对照预测 "+fixed(sel[baseline])+" 天，加海温预测 "+fixed(sel[rich])+" 天。";
by("tab").replaceChildren();for(const r of data){const tr=document.createElement("tr");if(r[0]===year)tr.className="selected";for(const [j,val] of [r[0],r[2],fixed(r[1]),r[3],fixed(r[baseline]),fixed(r[rich])].entries()){const t=document.createElement("td");if(j===0){const bt=document.createElement("button");bt.textContent=val;bt.addEventListener("click",()=>{by("yr").value=r[0];render()});t.append(bt)}else t.textContent=val;tr.append(t)}by("tab").append(tr)}}
for(const id of ["site","metric","base","yr"])by(id).addEventListener("change",render);render();
</script></html>"""
    payload=json.dumps(groups,ensure_ascii=True,separators=(",",":"))
    (ROOT/"explorer.html").write_text(body.replace("DATAHERE",payload),encoding="utf-8")

if __name__=="__main__": main()
