# 长期积分与二氧化碳敏感度

## 实验设计

以 1850 年的年平均 CO₂ 为共同的工业化前浓度，使用固定现代轨道参数和随季节变化的日平均日照，在公历上推进三维大气、陆面、海冰和三维海洋。先以固定 CO₂ 积分 509 年。逐年计算全球最低模式层气温，在第 500 至 509 模式年中分别选取最暖、最冷年的年末状态，保留大气和海洋的完整记忆。将历法起点重置为 1850 年 1 月 1 日后，暖、冷成员分别运行自己的固定浓度对照和历史 CO₂ 试验。两个理想化分支都从暖成员的同一状态出发。

| 分支 | 年份（含首尾） | CO₂ |
| --- | --- | --- |
| 固定对照，暖与冷各一条 | 1850–2014 | 使用同一份历史数据的 1850 年均值 |
| 历史，暖与冷各一条 | 1850–2014 | 按年份读取面积和月份天数加权的全球平均浓度 |
| 每年增加 1%，暖成员 | 1850–1989 | 每步中点取 $C=C_0(1.01)^t$，$t$ 计入当年已过比例 |
| 突增四倍，暖成员 | 1850–1999 | 第一步起为 $4C_0$ |

原教程使用 T21、十层大气、十六层海洋和月度历史 CO₂。本项目保留预热、配对分支、年份、倍增与回归窗口，使用三层大气、三层海洋和年度历史 CO₂。理想化海陆位置与统一 700 m 海深限制了空间解释。[教程 6.2 历史实验](https://sunmoumou1.github.io/PlaSiC/tutorial/6-experiments/6.2-historical-experiment-1850-2014/) · [教程 6.3 理想化实验](https://sunmoumou1.github.io/PlaSiC/tutorial/6-experiments/6.3-idealized-co2-experiments-tcr-ecs/) · [CO₂ 数据来源](../data/README.md)

## 如何重跑和核对

在仓库根目录安装长积分依赖后，用新的输出目录运行。多进程并行针对彼此独立的分支。每一条分支仍按时间顺序推进。可以把工作进程数降至 1。

~~~powershell
python -m pip install ".[longrun]"
python -m learning_gcm.fast_climate --case suite --out runs/long-suite --truncation 2 --dt 3600 --workers 3
~~~

大气的密集变换矩阵来自标准谱动力核。陆面、海洋和物理参数化使用相同系数与时间分裂顺序。这条加速路径在小网格上编译循环。以下测试可直接核对标准计算和加速计算的温湿增量、风、海洋温盐与流速、动量和热通量，以及连续 36 步的完整状态与时间平均诊断。

~~~powershell
python -m unittest discover -s tests -p test_fast_physics.py -v
python -m unittest discover -s tests -p test_long_diagnostics.py -v
~~~

也可以用普通 NumPy 在一个已选定的暖成员初值上重跑第一年，逐年输出依照相同方式累积。对比年平均量时，气候轨迹在长期积分中可能受浮点舍入影响。

~~~powershell
python -m learning_gcm.long_runs --case historical --out runs/numpy-year --initial docs/results/warm.npz --truncation 2 --dt 3600 --years 1
~~~

## 各列的物理含义

全球平均以高斯纬向权重和均匀经向权重计算。年平均使用相同步长的逐步诊断，闰年自动多一天。`lowest_air_temperature_K` 是最下层全层点（$\sigma=5/6$）的气温。`surface_temperature_K` 是陆表或海表的皮肤温度。两项分别保留。对照 PlaSiC 的近地面温度或实际 2 m 气温时，必须考虑垂直代表高度。海洋温度同时按湿面积与三层厚度加权，顶边净辐射向下为正。

对于历史分支，分别给出 2005–2014 年的平均气温相对于本成员 1855–1859 年对照平均值的变化，以及相对于其 2005–2014 年同年对照的变化，方便辨认残余漂移。对于理想化实验，在对照试验前 150 个年平均上拟合 $\widehat X_{\rm ctl}(y)=a+by$，各分支使用同一年份的 $\Delta X(y)=X_{\rm exp}(y)-\widehat X_{\rm ctl}(y)$。

$$
\mathrm{TCR}=\frac{1}{20}\sum_{j=61}^{80}\Delta T_j,\qquad
\Delta N=F_{4\times}+\lambda\Delta T,\qquad
\mathrm{ECS}_{\rm eff}=-\frac{F_{4\times}}{2\lambda}.
$$

第一个试验年计为 1。TCR 取 1910–1929 年。Gregory 回归用四倍 CO₂ 的第 2 至 150 年，共 149 个年平均。截距估计四倍强迫。将其对应的平衡增暖减半，得到每次加倍的有效 ECS。拟合还输出斜率与 $R^2$。这些敏感度表示本项目给定网格、辐射近似和混合层参数的响应。

## 全年数值交叉核验

从同样的冷启动场和固定 CO₂ 出发，各用标准 NumPy 算法和编译算法计算一个完整平年。两次起点的公历年份不同，均从 1 月 1 日零时开始，同一固定轨道在平年的逐步日照相同。表列出两种算法的年均诊断之差的绝对值。[逐项数值](results/backend-validation.json)

| 网格 | 时间步数 | 最低层气温（K） | 地表皮温（K） | 净向下 TOA（W m⁻²） |
| --- | ---: | ---: | ---: | ---: |
| T1，2 × 4 | 4,380 | $1.14\times10^{-13}$ | $1.14\times10^{-13}$ | $2.74\times10^{-12}$ |
| T2，4 × 8 | 8,760 | $5.68\times10^{-13}$ | $1.14\times10^{-13}$ | $5.10\times10^{-12}$ |
