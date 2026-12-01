# 第六章 · 用实验检验模式

## 6.1 同一台电脑上比较速度和内存

~~~sh
python -m learning_gcm.experiments benchmark --steps 48
~~~

暖机一步后，对每步完整的动力、大气物理、海冰、陆地和海洋计算计时。下表给出 Windows、Python 3.14、NumPy、3 大气层、1800 s 步长下的实测中位数。当时电脑也在运行其他案例，适合核对数量级。内存一栏为大气预报谱系数和地表状态数组的字节总数；工作区、谱变换矩阵和 Python 进程还会额外占用内存。

| 截断 | 纬度 × 经度 | 单步中位数 | 预报状态字节 |
| --- | --- | ---: | ---: |
| T3 | 5 × 10 | 9.64 ms | 10,578 |
| T5 | 8 × 16 | 11.13 ms | 26,048 |
| T10 | 16 × 32 | 32.23 ms | 99,408 |

## 6.2 历史 CO₂ 与对照实验

历史实验用 1850–2014 年逐年 CO₂ 驱动辐射。先按纬带面积加权，再按各月天数求年平均，得到 1850 年 284.3095 ppm、2014 年 397.5382 ppm。对照实验固定在第一年的 CO₂。比较时，强迫试验与对照应采用同一初态、日历、物理方案和分辨率；只有相同年份的差才作为强迫响应。[年序列](../data/historical-co2.csv) · [数据处理](../learning_gcm/experiment_data.py)

以下从仓库根目录运行。--until 指定不包含在积分内的年份，故跑到 2014 年末应填 2015。--out 使用新目录。检查安装可先设置 --days 2，再运行完整年份。面积加权均值、降水和能量收支随时间写入 diagnostics.csv。

~~~sh
python -m learning_gcm.experiments run --case historical --start 1850-01-01 --until 2015 --daily-mean --out runs/historical
~~~

上面一条从理想化初态出发，便于检验日历和强迫。成套科学比较还需要预热、分支和配对对照，可用一条命令完成。它会生成逐年 CSV、分支存档以及漂移和敏感度诊断。

~~~powershell
uv run --locked --extra longrun python -m learning_gcm.fast_climate --case suite --truncation 2 --dt 3600 --workers 3 --out runs/long-suite
~~~

另可在小网格单独检查跨圈层预算。五日 T5 算例的全球水储量变化误差约为 $7\times10^{-11}$ kg/m²，计入海洋动能和密度异常势能后的总能收支残差约为 −0.61 W/m²。辐射和相变的柱收支闭合，并不能保证动力耗散的能量也全部回到热库。[诊断命令、物理边界与推导](budgets.md)

## 6.3 理想化 CO₂ 情景

年增 1% 试验中 $C(t)=C_0(1.01)^t$，$t$ 按日历折算成年，翻倍时刻为 $\ln2/\ln1.01=69.66$ 年；突增试验从首步起使用 $4C_0$。辐射模块据此更新长波光学厚度。对照试验同样积分，陆地、海冰与海洋自由演化。在 [长试验记录](long-runs.md) 中查阅实际使用的初态、时间长度和逐年诊断。

## 6.4 从存档精确续跑

~~~sh
python -m learning_gcm.experiments run --case one-percent --days 2 --out runs/part1
python -m learning_gcm.experiments run --restart runs/part1/restart.npz --days 2 --out runs/part2
~~~

restart.npz 保存大气谱系数、地形、所有陆面和海洋数组、历法与积分参数。命令行实验还存入情景及历史强迫表。未指定新情景时会按原强迫续算。临时文件完整写入后才替换存档。独立回归从 1999 年 12 月 31 日跨入新年，比较不断点积分和中途换进程所需的全部状态，两条路线的大气、土壤、冰、海水温盐与流速逐元素相等。动力核心支持两时间层的 leapfrog 滤波历史；长期湿耦合案例使用单步半隐式动力加物理分步法，避免两步格式处理快速凝结时的湿度振荡。[耦合实现](../learning_gcm/climate.py) · [续跑测试](../tests/test_climate.py)

## 6.5 T42 冷启动

下载教程指定版本的八个下边界文件，检查经纬度、孤立值、时间槽和单位，用真实地形、地表温度、海陆分布和海冰初始化。实际 T42 网格为 64 × 128。仓库附带场值审核和四步共 480 秒的运行记录。这个短测试检查读取、方向、单位与进入耦合时间步的全过程。[案例](../tools/t42_case.py) · [实测输出](experiments/t42-cold-start.json)

## 6.6 由 ERA5 初始化的十天预报

以下命令准备公共资料，并为每个日期各运行一次直接起报、一次松弛起报。同一串模式状态同时用于大气场、2 米空气温度和逐格 24 小时降水检验。结果保存在新目录的 verification 子目录；原始资料缓存可以复用。

~~~powershell
uv run --locked --extra inputs python tools/reproduce_weather.py --out runs/weather
~~~

2020 年 1 月 15 日、7 月 15 日和 9 月 1 日 00 UTC 各出发一次。读取同日起报的空气温度、比湿、风、地面气压、地形和海温，插值到模式网格与 σ 层。把每 24 小时的预测与对应时刻的 ERA5 对齐，持续性预报保持起报时的 ERA5 场。两个预报在同一有效格点集合上计分。若 $w_i$ 为格点面积，则

$$\mathrm{RMSE}(f,y)=\sqrt{\frac{\sum_i w_i(f_i-y_i)^2}{\sum_i w_i}}.$$

零时效模式也可能有误差，因为水平方向截断并经过垂直坐标转换。地表以下和模式层范围外的位置会排除。逐日记录同时保存有效面积占比。三次个例可以比较误差如何增长；气候统计意义上的平均预报技巧需要更多独立起报日期。[冬季](experiments/forecast-winter2020.json) · [夏季](experiments/forecast-summer2020.json) · [9 月](experiments/forecast-typhoon2020.json) · [取数与运行说明](experiment-data.md)

每个起报日期各跑两次。第一种从起报分析直接出发，第二种利用起报前 12 小时的分析松弛调整初态。起报后的十天都自由积分。对两种模式和持续性预报取共同有效面积比较。冬季 T850 第十天的 RMSE 分别为 5.73、5.55、4.47 K；三例的 850 hPa 矢量风则都由模式获得更低误差。完整八项指标另存于逐日记录。图中实线是直接初值，虚线是松弛初值，点线是持续性预报。

![三种起报日期下，850 hPa 温度和 500 hPa 位势高度误差的十天演变](experiments/forecast-rmse.png)

近地面和降水另存两组检验。2 米空气温度由皮温与最低层空气位温的中性表层廓线诊断，再与真实 ERA5 2 米分析比较。降水逐步累积满 24 小时，以 1990–2019 年的逐格气候概率和湿日阈值判别干、弱、强三类。第十天三个个例等权平均 SEEPS 分别为直接起报 0.971、松弛起报 0.952、持续性 0.813（越低越好）。[2 米气温推导与结果](near-surface.md) · [降水公式与逐日结果](precipitation.md) · [气候概率与阈值来源](precipitation-data.md)

仓库附带的小体积年序列和预报评分足以重画首页的四幅图。以下命令不需要重新下载 ERA5 或再次执行长积分。

~~~powershell
uv run --locked --extra plots python tools/plot_experiments.py --out runs/overview.png
~~~
