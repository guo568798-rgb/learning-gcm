# 十个观测站，放在哪里？

这是一个可以在个人电脑上复现的大气资料同化实验。把理想化纬圈分成 40 格，你只有 10 个站。把它们均匀铺开，或者全放在一段，在哪种情况下能更准确地估计整圈状态？如果只想估准那一小段，答案会变吗？

## 从哪里开始

1. 直接在浏览器打开 `field-notes.html`，无须联网。两页手记给出了布站示意、实测结果、预报曲线和局地化敏感性。
2. 在 VS Code 或 Jupyter 打开 `lab.ipynb`。先读第 1 节，写下你对全域与局部的预测，再看图。已嵌入本次运行的输出；若重新执行，要先解压整个项目并以本目录为工作目录。
3. 阅读 [NEDAS 的在线教程](https://nedas.readthedocs.io/en/latest/examples.lorenz96.html)，或[在 Colab 打开原作者的 notebook](https://colab.research.google.com/github/myying/NEDAS_tutorials/blob/main/2.validation_with_lorenz96.ipynb)。想看同化怎样随时间反复进行，可以从原例的观测配置和误差曲线入手。启动原教程可能需要登录 Google 并按其说明安装 NEDAS。随包实验独立实现，可以只在本地使用 NumPy。

**和 learning-gcm 的衔接。** [上次的 ERA5 试验](https://github.com/guo568798-rgb/learning-gcm/blob/main/docs/experiment-data.md)用再分析场在起报前调整模式，再检验自由预报。这里改成能知道真值的数值试验。现在可以控制站网的位置和观测噪声，还能把两套站网都没有观测的区域单独拿来检验。

## 复现实验

在解压后的本目录打开终端。数值脚本仅依赖 Python 和 NumPy。随包数据使用 Python 3.14.6 和 NumPy 2.5.4 生成。不同平台或浮点库可能造成数值末位差异，较长的混沌轨迹未必逐点一致。

```bash
python -m pip install numpy
python -m unittest discover -v
python experiment.py --out results
python sensitivity.py --out results
python forecast.py --base results/summary.json --out results
python build_report.py
```

在 Windows PowerShell 已装好 `uv` 时，也可直接运行 `uv run --with numpy python experiment.py --out results`。在 WSL 中，如果环境使用 `python3` 命令，请相应替换。需要运行交互练习时，再在所选环境安装 Jupyter 与 IPython。

**想先看一次冒烟试验**，用下面的命令把少量结果写到新目录。它仅用于验证能否运行，不适合估计效应大小。保留 `results/` 中的原数据可随时回头核对。

```bash
python experiment.py --seeds 2 --cycles 35 --burn-in 10 --out quickcheck
```

## 数学与实验设计

单层 Lorenz-96 模式的方程为

```text
dX[j]/dt = (X[j+1] - X[j-2]) * X[j-1] - X[j] + F,    F = 8.
```

下标沿 40 格的圆环循环。状态是一个无量纲量。没有为每格指定现实经纬度或气象变量，结果的单位也不是开尔文或米每秒。

| 设置 | 本次取值与作用 |
|---|---|
| 真值轨迹 | 每个种子生成独立初态，用四阶 Runge–Kutta 先积分 1,600 步，再生成带噪声的观测。 |
| 观测与更新 | 每 4 个小步更新一次，小步长 0.0125。观测是直接读数，加独立、零均值、标准差 1 的高斯误差。两套站网在重合格点拿到相同的读数。 |
| 初值与集合 | 每个种子共用 24 个初始成员。先以真值加噪生成不完美的初始均值，再围绕该中心构造集合。 |
| 实验组 | 无观测自由集合、每 4 格布 1 站、连续 10 格布站、40 格全部布站。一个种子内两套稀疏站网同步旋转同样的格数，在整个同化阶段保持固定。 |
| 估计方法 | 逐站进行确定性集合平方根滤波（EnSRF），以集合估算观测点与其他格点的预报误差关联。分析前集合离均差乘 1.04。Gaspari–Cohn 局地化默认半宽 4 格，距离达到 8 格的一次直接更新权重为零。无观测组不做更新或膨胀。 |
| 主评分 | 各时刻以集合平均估计减去真值，先在空间算 RMSE，再平均第 51–200 周期，最后平均 12 个种子。12 个独立种子为 0–11。 |
| 公平比较 | 两种稀疏站网重合 3 格，并集 17 格。除了全域评分，还在共同未被观测的 23 格上比较。各自未观测的 30 格是不同子集，应谨慎比较。 |
| 不确定性 | 按完整种子配对重采样 10,000 次，取均值差的 2.5% 与 97.5% 分位数，不把相邻周期当作独立样本。 |
| 预报延伸 | 以每个种子第 200 周期的最后一次更新单独起报，之后在无观测条件下分别积分所有成员，按 0.05 模式时间抽样，至 2.0。每个时效的区间分别计算。 |

### 什么来自教程，什么是本项目做的

NEDAS 已介绍 Lorenz-96、集合滤波、观测网络配置与时间误差图。本项目没有运行 NEDAS 软件，也没有声称复现其原始误差数值。`experiment.py` 是针对上面试验的 NumPy 实现，配套工作包括等站数的配对布站比较、同一未观测区域评分、局地化敏感性和停收观测后的自由预报。布站与预报误差是大气科学的经典问题，这组学习实验没有提出新的滤波算法。

### 如何解释实测结果

默认设置的全域分析 RMSE 是均匀 1.335、集中 3.147。在共同未观测的 23 格上，两者分别是 1.508 和 3.600。把评分目标移到集中设站的那一段，本项目的逐格时间 RMS 平均则更支持集中布站。这个区域指标与全域时间平均空间 RMSE 的开方顺序不同。

局地化半宽取 2、4、8 格时，均匀布局在三个设置中均有较低的全域误差，但优势大小并不恒定。全参数网格、真实地形、模式误差、事故缺测和观测误差相关性都未纳入。自由预报只从每个种子选一个时刻起报。不能把这些百分比或时间直接当作气象业务收益，也不能断定哪种布局对所有地区最好。

## 文件索引

| 文件 | 用途 |
|---|---|
| `experiment.py` / `test_experiment.py` | 主实验、站网定义、模型积分、滤波更新和单元测试 |
| `forecast.py` / `test_forecast.py` | 关掉观测后的集合预报与检验 |
| `sensitivity.py` | 在相同种子上复算三个局地化半宽 |
| `results/summary.json` | 配置、种子、站网旋转量、各方案均值和配对区间 |
| `results/per_cycle.csv` / `results/per_seed.csv` | 逐周期的预报与分析误差，以及舍去初始周期后的每组均值 |
| `results/spatial.csv` | 各格点的时间 RMS；相对格号按站网起点对齐 |
| `results/forecast_*.csv` / `results/sensitivity_*.csv` | 预报时效与敏感性试验的逐种子数据和汇总 |
| `build_report.py` | 读取默认实验的结果，生成中文版 `field-notes.html` |

## 下一步可以由你独立完成

保留 10 个站，把它们分成相对编号 0–4 和 20–24 的两簇，对比已有布局。先在空白区画出你预期的误差剖面。编程时可以复制项目，在副本的 `network_sites` 中将集中组改成这两簇，给新组使用清楚的标签或在单独输出目录标明“原 cluster10 已换成双簇”。跨三种布局先报告同一个全域评分。如果比较未观测区域，重算三者未观测位置的交集。

**可以带去找老师讨论的问题**是“如果关注的是下游的预报误差，而非观测站附近的当前误差，新增一个站究竟应该放在哪里？”一个可做的下一步是在固定目标区域和验证时效后，预先指定几种候选点，只用预测时可以获得的信息选站，在另外的种子和时刻上检验收益。

### 参考资料

- [NEDAS 教程与原始 notebook](https://nedas.readthedocs.io/en/latest/examples.lorenz96.html)。
- [NCAR DART 对 Lorenz-96 方程、模式变量和边界的说明](https://docs.dart.ucar.edu/en/latest/models/lorenz_96/readme.html)。
- [Whitaker 与 Hamill（2002），确定性集合平方根滤波](https://journals.ametsoc.org/abstract/journals/mwre/130/7/1520-0493_2002_130_1913_edawpo_2.0.co_2.xml)。
- [Lorenz 与 Emanuel（1998），补充气象观测的选址与预报误差](https://texmex.mit.edu/ftp/pub/emanuel/PAPERS/lorenz98.pdf)。原论文研究动态选择补充观测地点，本项目比较固定站网。
