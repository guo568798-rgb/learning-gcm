"""Build an executed beginner notebook; no Jupyter dependency for the build."""
from pathlib import Path
import contextlib,io,json,os

HERE=Path(__file__).resolve().parent
def main():
    os.chdir(HERE)
    cells=[]; scope={}; count=0
    def md(text):cells.append(dict(cell_type='markdown',metadata={},source=text.strip().splitlines(True)))
    def code(source):
        nonlocal count
        count+=1; buffer=io.StringIO()
        with contextlib.redirect_stdout(buffer):exec(compile(source,'<walkthrough>','exec'),scope)
        cells.append(dict(cell_type='code',metadata={},execution_count=count,source=source.strip().splitlines(True),
                          outputs=[dict(output_type='stream',name='stdout',text=buffer.getvalue().splitlines(True))]))
    md('''# 从 2015 年 5 月起报，一步步检验 ENSO

解压整个文件夹，然后在本目录打开。需要 Python、NumPy 和运行 Notebook 的环境。所有实况与回报都已保存，重跑不用联网。

先想象自己处于一个历史时点：最近知道海温偏暖，半年后会继续变暖吗？先写下你认为最难打败的简单方法，再运行下面的单元。''')
    code('''from pathlib import Path
import csv
import numpy as np
from hindcast import idx, label, load_series, make_features, forecast_at
root=Path.cwd()
def table(name):
    with (root/'results'/(name+'.csv')).open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))
dates, sst, soi=load_series(root/'data'/'indices.csv')
orig='2015-05'; lead=6
i=int(np.flatnonzero(dates==idx(*map(int,orig.split('-'))))[0])
print('最后可用海温',label(dates[i]),float(sst[i]),'°C')
print('最后可用 SOI',label(dates[i-1]),float(soi[i-1]),'指数单位')
print('将要预测的月份',label(dates[i]+lead))''')
    md('''## 1　先预报，再揭晓

时效为 6 个月。训练时，最晚可以用哪个起报月的样本？若训练样本 2014-11 的标签是 2015-05，它能用吗？2014-12 的标签呢？''')
    code('''features=make_features(dates,sst,soi)
pred,meta=forecast_at(dates,sst,features,i,lead)
print('加入的历史训练月数',meta['train_n'])
print('最晚训练标签',meta['latest_train_target'])
print('对应的最晚训练起报月',label(dates[i]-lead))
for method,num in pred.items():print(f'{method:12} {num:+.3f} °C')''')
    code('''observed=sst[i+lead]
print('揭晓实况',label(dates[i+lead]),f'{observed:+.2f} °C')
for m in ['persistence','damped','sst','sst_soi']:
    print(f'{m:12} 有符号误差 {pred[m]-observed:+.2f} °C')''')
    md('''## 2　给自己的代码设一道陷阱

把 2015 年 6 月以后的海温和 5 月以后的气压全部换成荒唐的数字。假设特征、标准化和训练代码真的遵守起报时钟，刚才的五个预测会变吗？先猜，再运行。''')
    code('''bad_sst=sst.copy(); bad_soi=soi.copy()
bad_sst[i+1:]=99999; bad_soi[i:]=-99999
check,meta2=forecast_at(dates,bad_sst,make_features(dates,bad_sst,bad_soi),i,lead)
print('未来值被改写后，最大预报差为',max(abs(check[m]-pred[m]) for m in pred))
assert check==pred''')
    md('''## 3　看起来有用的变量，实际上多贡献了多少？

先把比较对象定好。若你要单独判断气压的价值，应该与持续性、季节阻尼，还是仅海温模型比较？下面只取相同的 408 个起报月。负差表示左边的模型误差更小。''')
    code('''for r in table('paired_intervals'):
    if int(r['lead'])==lead and r['left']=='sst_soi':
        diff,lo,hi=(float(r[k]) for k in ('diff_rmse','lo','hi'))
        print(f"联合模型减 {r['right']:12} {diff:+.3f} °C，区间 [{lo:+.3f}, {hi:+.3f}]")''')
    md('''![预报时效与误差](results/lead-skill.svg)

## 4　春季起报后六个月是哪个季节？

如果只说“春季难预测”，同学可能以为你说的是验证 3–5 月。这里的春季指起报月，验证月落在 9–11 月。秋季起报组恰好反过来。试着对照目标海温的波动大小和两种评价指标。''')
    code('''for r in table('spring_autumn_contrast'):
    if r['model']=='sst_soi':
        a,b,lo,hi=(float(r[k]) for k in ('mam_origins','son_origins','paired_lo','paired_hi'))
        print(f"{r['metric']:14} 春季 {a:.3f}  秋季 {b:.3f}  春减秋区间 [{lo:+.3f}, {hi:+.3f}]")''')
    md('''![各起报月份的相关系数](results/seasonal-correlation.svg)

## 5　一道新问题

固定目标月为 11 月。在原表里，分别选出 2 月、5 月、8 月起报的 9、6、3 个月时效。先在**所有可配对的验证年份**比较误差是否逐步变小，再找最出乎预期的一年解释。下面只给出定位记录的方法，保留跨年筛选、分组和评分让你自己完成。
''')
    code('''archive=table('hindcasts')
example=[r for r in archive if r['target']=='2015-11' and int(r['lead']) in {3,6,9}]
for r in example:
    print(r['origin'],'→',r['target'],'预测',f"{float(r['sst_soi']):+.2f}",'实况',r['actual'])''')
    md('''**提醒**　这个数据集给的是事后整理的观测指标。即使训练切分完全正确，也不能把预报写成“当年的 NOAA 真实业务预测”。模型的一个相关特征也不能单独证明海气之间的因果关系。''')
    for i,c in enumerate(cells):c['id']=f'enso-{i+1:02}'
    nb=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',name='python3',language='python'),
                                      language_info=dict(name='python',version='3')),nbformat=4,nbformat_minor=5)
    (HERE/'walkthrough.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print(f'Executed {count} code cells.')

if __name__=='__main__':main()
