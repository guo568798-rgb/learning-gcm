"""Build a literate exercise with real outputs by executing its independent analysis cells."""
import contextlib,io,json
from pathlib import Path
base=Path(__file__).resolve().parent
def main():
    cells=[];ns={};number=0
    def md(s):
        cells.append(dict(cell_type="markdown",metadata={},source=s.splitlines(True)))
    def code(s):
        nonlocal number
        number+=1;out=io.StringIO()
        with contextlib.redirect_stdout(out):exec(compile(s,"maysak_lab.ipynb","exec"),ns)
        cells.append(dict(cell_type="code",execution_count=number,metadata={},source=s.splitlines(True),
            outputs=[dict(output_type="stream",name="stdout",text=out.getvalue().splitlines(True))]))
    md("# 一个涡度峰，算台风中心吗？\n\n用约 30 分钟分析一场真实台风。只需要 NumPy，数据已随包提供。先在本目录启动 Jupyter。每次看输出前，先预测会看到什么。")
    md("## 1　能分辨多远？\n\n不看气压或风场，只看模式格点。把最佳路径吸附到最近格点，求最理想的格点定位还能剩多少误差。")
    code('import numpy as np\nfrom track import BASE,best_track,distance,vorticity,experiment,link,candidates\nfrom steering import step_trajectory\nfrom subgrid import vertex\nd=np.load(BASE/"data"/"direct.npz")\nlat,lon=d["latitude"],d["longitude"]\ntruth=best_track()\nfor hour in (0,24,48):\n    y,x,_=truth[hour]\n    floor=np.min(distance(y,x,lat[:,None],lon[None,:]))\n    print(f"+{hour:2} 小时，格点带来的最低偏差 {floor:.1f} km")')
    md("## 2　读一次模式的风场\n\n850 hPa 约在低对流层。用球面差分把东西、南北风转为相对涡度，寻找局地极大。先猜测两个模拟是否会比格点几何下限多偏一个完整网格。")
    code('for key in ["analysis","model"]:\n    hrs=d["analysis_lead"] if key=="analysis" else d["lead"]\n    w=vorticity(d["u_"+key],d["v_"+key],lat,lon)*1e5\n    cs=[candidates(f,lat,lon,"vorticity",1.) for f in w]\n    fixes=link(cs,hrs)\n    for hour,p in zip(hrs,fixes):\n        if hour in [0,24,48] and p:\n            y,x,_=truth[int(hour)]\n            print(key,int(hour),round(p[0],2),round(p[1],2),round(float(distance(y,x,*p[:2]))))')
    md("## 3　内插一定更好吗？\n\n试试以九个格点拟合一个小山峰。如果表面不是峰，或峰顶超出中间格点半格范围，应当返回缺测。观察误差是放大还是缩小。")
    code('for key in ["analysis","model"]:\n    w=vorticity(d["u_"+key][-1],d["v_"+key][-1],lat,lon)*1e5\n    # These indices refer to the +48 h linked vorticity maximum, never to the best-track location.\n    hrs=d["analysis_lead"] if key=="analysis" else d["lead"]\n    allw=vorticity(d["u_"+key],d["v_"+key],lat,lon)*1e5\n    p=link([candidates(a,lat,lon,"vorticity",1.) for a in allw],hrs)[-1]\n    sub=vertex(w,lat,lon,np.abs(lat-p[0]).argmin(),np.abs(lon-p[1]).argmin())\n    print(key, "无合格次格点峰" if sub is None else f"内插后偏差 {distance(*sub,*truth[48][:2]):.1f} km")')
    md("## 4　只用环境风推动起报中心\n\n先运行主试验。随后把风层改为单独的 500 hPa，把环带改为 400–1,200 km，再回答改变了什么。先写下你修改的理由，再看哪组误差小。")
    code('for clock in ["latest","frozen_initial"]:\n    path=step_trajectory(d,"model",[850,700,500,300],500,1500,clock)\n    h,y,x,u,v,n=path[-1]\n    print(clock, f"{y:.2f} N, {x:.2f} E；偏差 {distance(y,x,*truth[48][:2]):.1f} km")')
    md("## 5　自己写下结论\n\n① 格点空间误差与模式北移偏慢，各有哪些证据？② 若每次中心失踪都用最佳路径重启，会引入什么不公平的信息？③ 挑九组环带和高度中误差最低的一组，有资格称为改进吗？\n\n参考判断：再分析格点误差在三个日期与几何下限相同；自由积分 48 小时偏差超过 1,000 km，内插之后仍大。重启和挑选最佳方案都引入验证信息。下一次检验应先固定方法，再换风暴。")
    for i,c in enumerate(cells):c["id"]=f"cell-{i:02d}"
    nb=dict(nbformat=4,nbformat_minor=5,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3"}},cells=cells)
    (base/"maysak_lab.ipynb").write_text(json.dumps(nb,ensure_ascii=False,indent=1)+"\n",encoding="utf-8")
if __name__=="__main__":main()
