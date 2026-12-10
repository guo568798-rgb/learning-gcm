# 一个球面急流上的波为什么一天能翻倍？

这是一个可以从方程、代码和输出三头核对的干大气实验。计算直接调用 [learning-gcm 的固定版本](https://github.com/guo568798-rgb/learning-gcm/commit/0aaaaf819a9c436fee6375aa2f7ea05de9fac78c) 的 `PrimitiveCore`。打开本目录的 `report.html` 可以离线查看图表。只有从头重新计算时才需要原核心。

## 首次复现

需要 Python 3.11 或以上、NumPy 1.26 至 2.x。以下命令从本目录运行。`upstream.py` 只获取三个确定版本的文件并校验其 Git blob，之后所有实验都可以离线运行。如果已有同版本仓库，把下列 `../gcm-source` 换成仓库根目录并跳过下载。

```shell
python upstream.py ../gcm-source --fetch
python run.py --source ../gcm-source --quick --out quick-results
python run.py --source ../gcm-source --out rebuilt --jobs 2
python shortwave.py --source ../gcm-source --out rebuilt --jobs 2
python time_discretization.py --source ../gcm-source --out rebuilt/time_step_spectrum.csv
python make_report.py --results rebuilt --out rebuilt/report.html
python verify.py --results rebuilt
```

如果只想读原数据，`results/spectra.csv` 记录主要特征值扫描，`results/shortwave.csv` 补足短波，`results/integration_summary.csv` 汇总配对积分。各实验每 6 小时的轨迹在 `results/trajectories/`。结果目录的 `modes/*.npz` 中，`seed` 是归一为 1 m/s 质量加权风速均方根的复谱扰动，`eigenvalues_per_second` 按实部从大到小排列。数组使用经向波数 m、球谐总阶 l 与上游相同的排列。`results/nonlinear_maps.npz` 提供地面气压和各层温度相对同时间对照的全球格点场，附经纬度和 σ。气压单位 hPa，温度单位 K。

## 一　先检验背景会不会自己发展

取平坦地形、均匀地面气压 100000 Pa、零水汽、零外强迫、不加超扩散。顶到底等分 σ 层，完整层位于界面中点。记 μ = sinφ。规定纬向风

$$
u_k=U_k\cos\varphi F(\mu),\qquad U_k=U_*(1-\sigma_k),\qquad F=b\mu^2(1-\mu^2),\quad b=(0.4\,0.6^{3/2})^{-1}.
$$

风速在两半球约 39.2° 纬度最大。U* 是外推至模式顶的急流尺度，网格上的峰值略小。梯度风平衡要求

$$
\frac{d\Phi_k}{d\mu}=-2\Omega a U_k\mu F-U_k^2\mu F^2 .
$$

右端两项分别积分后得到两个最高次数为 6、10 的多项式。每层位势扣除其全球均值，通过原动力核心的离散静力矩阵 H 解出温度距平 $T'= (R_d H)^{-1}\Phi'$，再叠加背景 $215+74\sigma^{0.8}$ K。这样同一套数值静力方程和梯度风关系在积分之前就匹配。可在 `jet.py` 的 `background()` 对照多项式和层结。表中的“静稳定”是相邻 σ 层间位温向上增加，它检验的是离散层间层结。

## 二　从原动力倾向寻找可增长的波

以完整非线性倾向 F 为对象，在平衡背景 $X_0$ 两侧作中心差分。系数使用量级 $10^{-5}$ s⁻¹（涡度、散度）、1 K（温度）与 0.01（归一地面气压）缩放。背景具有经向轴对称性，每个纬向波数 m 的扰动独立构成一个复线性块。对每个列方向 e，

$$
Je \approx [F(X_0+\epsilon e)-F(X_0-\epsilon e)]/(2\epsilon),\qquad \epsilon=0.01.
$$

每个 m 只对 l=m,…,T 取系数，水汽固定为零。另用随机复方向和 0.003 的差分间隔重新验算 J 的作用，以检查遗漏实部、虚部和尺度的错误。求 $Jv=\lambda v$ 后，Re λ 是**振幅**增长率，动能在纯线性模态下的指数率为其两倍。向东为正的经度下，传播角速度为 −Im λ / m。单个线性模态的预测是 $X'(t)=\mathrm{Re}(v e^{\lambda t})$ 对应的实物理场。

## 三　尝试推翻线性预测

1. 在无扰动背景和加入扰动的背景上分别运行原核心的完整非线性更新，并逐时相减。采用高斯面积权重与 σ 厚度权重计算水平风扰动均方根。这里的质量权重对应初始恒定的地面气压。
2. 将初始风扰动从 0.01 增至 0.1、1 m/s，比较同一时刻的相对增幅。弱扰动的初始三个模式日用于拟合斜率。大振幅组保留八天，用来辨别何时偏离指数外推。
3. 水平波数扫描在 T12、T16、T20 上涵盖所有可解析的非零纬向波数。T24 只取选定的波数。固定 m=5，分别改 σ 层数和急流强度，可以检查水平均匀静止大气、分层较粗和时间步长变化时结论是否仍成立。
4. `time_discretization.py` 从连续切线矩阵 J 和原核心半隐式线性算子 W 出发，构建包含前一滤波状态的双时间层增幅矩阵。比较 $\log|\rho|/\Delta t$ 与实际积分拟合的斜率。这一步将时间离散误差与非线性振幅效应分开。
5. 查看独立动能预算和逐层数据，若随主包提供，可在相邻的 `review` 目录找到。该预算区分气压梯度做功、水平项和垂直平流，以同一扰动动能归一。

## 可继续研究的三个问题

- 将 `U_*` 从 0 逐渐增大，利用 `spectrum_job` 缩小 m=5 出现可测增长的区间。记录阈值判据、最大虚部与信噪比，无穷小的数值实部不能作为不稳定证据。
- 在相同初始模态上区分水平和垂直分辨率的作用。先固定 m，再比较最大的 m；不同分辨率可能选择不同分支，近简并的南北半球模态也会改变相位或奇偶性。
- 如果要加入超扩散，需要同步改变切线算子，并处理纬向基本流被扩散缓慢侵蚀的问题。直接把已有无耗散特征值与有耗散积分相比，会把基本流变化混进测量。

## 文献和适用范围

- [Jablonowski 与 Williamson（2006）](https://doi.org/10.1256/qj.06.12) 给出标准的平衡初态与斜压波测试，可用于进一步对接外部模式。本教程借鉴了平衡对照的思路，采用独立构造的风温场、正则模态种子和更粗的分辨率。
- [Simmons 与 Hoskins（1976）](https://journals.ametsoc.org/view/journals/atsc/33/8/1520-0469_1976_033_1454_biotsn_2_0_co_2.xml) 讨论了球面原始方程与准地转方程的斜压正则模态。
- [Simmons 与 Hoskins（1978）](https://journals.ametsoc.org/abstract/journals/atsc/35/3/1520-0469_1978_035_0414_tlcosn_2_0_co_2.xml) 给出了中纬度非线性斜压波生命周期的研究范例。

此处的同一动力核用于线性化和实积分，因此二者吻合检验了实现与解释的一致性。它无法替代解析外部解、多模式互比或天气个例验证。这里未引入真实地形、水汽、辐射或再分析资料。
