# 第二章　从一层无辐散流到多层静力大气

本章的 [PrimitiveCore](../learning_gcm/primitive.py) 独立推进球面上每层的相对涡度、散度、温度和质量加权比湿，以及一个共同的地面气压。地形通过地表位势进入静力积分，气压和温度均能激发水平重力波。示踪水汽在动力步中采用干空气气体常数；凝结、加热和地表交换由下一章施加。[教程 §2.1](https://sunmoumou1.github.io/PlaSiC/tutorial/2-dynamical-core/2.1-governing-equations/)

## §2.1–2.2 方程和调用顺序

读 PlaSiC 的源代码时，可以先换算下面三项。教程用无量纲速度及时间，本项目的输出使用 m/s 和 s。[PlaSiC 变量和单位](https://sunmoumou1.github.io/PlaSiC/tutorial/2-dynamical-core/2.1-governing-equations/) · [已复现的 PlaSiC 参考运行](reference.md)

| 量 | PlaSiC 教程 | 本项目及其含义 |
| --- | --- | --- |
| 柱质量 | 推进 $\pi=\log(p_s/p_0)$ | 推进 $P=p_s/p_0=e^\pi$，水平质量通量散度在全球积分为零 |
| 热力变量 | 推进 $T-T_0(\sigma)$，静力计算用虚温 | 推进绝对温度 $T$，静力积分用干温；水汽的辐射与相变反馈由物理过程处理 |
| 水汽 | 质量加权比湿 $(p_s/p_0)q$ | 推进同一质量加权量，格点输出除以 $P$ 恢复 kg/kg |

令 $P=p_s/p_0$，$\sigma=p/p_s$，$G=P\dot\sigma$，$\mathbf{v}=(u,v)$。在每层上下边界之间积分连续方程，

$$
\partial_t P=-\sum_k\Delta\sigma_k\nabla\cdot(P\mathbf v_k),\qquad
G_{k+1/2}=-\sum_{j\le k}\Delta\sigma_j[\partial_tP+\nabla\cdot(P\mathbf v_j)] .
$$

从顶端向下累加即可得到界面质量通量，顶部和底部都取零。定义 $q$ 为比湿，水汽方程推进 $Pq$，其水平通量为 $Pq\mathbf v$，垂直通量为 $Gq$。对整层积分时，相邻层在共同界面的通量互相抵消。动量与温度按

$$
\begin{aligned}
\partial_t\mathbf v &= -(f+\zeta)\mathbf k\times\mathbf v
-\nabla_\sigma(\Phi+|\mathbf v|^2/2)-R_dT\nabla\log P
-\dot\sigma\partial_\sigma\mathbf v,\\
\partial_tT&=-\mathbf v\cdot\nabla T-\dot\sigma\partial_\sigma T+
\frac{R_d}{c_p}T\left[\frac{\partial_tP+\mathbf v\cdot\nabla P}{P}+\frac{\dot\sigma}{\sigma}\right]
\end{aligned}
$$

求倾向。每步依次恢复风与气压，计算层质量辐合、界面通量、静力位势、绝对涡度力、压强梯度、温度倾向、示踪物通量，最后完成线性求解与时间滤波；显式物理源项可在倾向阶段加入。也可把物理过程作一个有限增量，并与单步预测校正器分步耦合。

## §2.3–2.4 水平变换和垂直格点

水平沿用第一章的三角截断球谐展开和高斯求积，求梯度时直接对基函数求导。对东西风和南北风，速度势与流函数由散度和涡度各自反演球面拉普拉斯算子得到；向量投影的南北向通量项分部积分后，极点边界通量为零。正反变换的矩阵与归一化见[数学附录](math-appendix.md)。

等间距 $\sigma$ 界面从 0 到 1；全层中心取算术平均。每层温度按分段常数，从地表积分 $d\Phi=-R_dT\,d\log\sigma$ 到该层中心。最上层的中心大于零，计算无须取 $\log0$。垂直标量通量使用上下层中心值的算术平均。谱截断若使一层出现负比湿，将该层的水平扰动相对其平均值等比缩小，保持层水量；起报或给定物理源项不应造成层平均水量为负。[教程 §2.4](https://sunmoumou1.github.io/PlaSiC/tutorial/2-dynamical-core/2.4-sigma-vertical-discretization/)

## §2.5–2.8 重力波、时间步、滤波和耗散

以静止、270 K、1000 hPa 的等温参考态线性化。每个球谐总波数 $l$ 都有一个独立的矩阵 $L_l$，耦合各层散度、温度和柱质量。压力梯度块使用 $l(l+1)/a^2$ 和静力积分矩阵；压缩增温块是自模式顶部向下累积的层散度，柱质量块是整柱散度的负值。对完整非线性倾向去掉这部分线性项，得到显式余项 $N$。每个波数的时间离散为

$$
(I-hL_l/2) X^{new}=(I+hL_l/2)X^{base}+hN(X^{center}).
$$

跨步积分时 $h=2\Delta t$，$base=n-1,center=n$。Robert–Asselin 滤波在中间时间层加上 $\epsilon(X^{n-1}-2X^n+X^{n+1})/2$，抑制奇偶步分离；重启需要保存新状态和已过滤的中间状态。没有前一层时，先走半步预测，再用预测值重新计算显式余项，整步校正。八阶谱耗散同样进入隐式矩阵，高波数衰减率与 $[l(l+1)]^4$ 成正比，保留球面平均和一阶固体自转。半隐式只处理线性参考重力波，平流和剩余非线性项仍有步长限制。[半隐式方法](https://sunmoumou1.github.io/PlaSiC/tutorial/2-dynamical-core/2.5-semi-implicit-gravity-wave-solver/) · [跨步滤波](https://sunmoumou1.github.io/PlaSiC/tutorial/2-dynamical-core/2.7-robert-asselin-filtering/)

## 实际验证

运行 `python -m unittest discover -s tests -p test_primitive.py -v`。一层无旋转、无耗散的等温参考态上，取 $P_2(\sin\phi)$ 的微小扰动，半层静力积分因子为 $\log2$。线性波的角频率 $\omega=\sqrt{6 R_dT_0(1+R_d\log2/c_p)}/a$ 可独立计算。六小时后，对归一化气压振幅与 $\cos\omega t$ 的比较如下。

| 步长（秒） | 振幅绝对误差 |
| ---: | ---: |
| 1800 | 0.02151 |
| 900 | 0.005380 |
| 450 | 0.001345 |

步长减半，误差约缩小为四分之一。其他测试覆盖 24 小时静止分层大气、固体自转风场、地形压力梯度符号、有限物理增量和全球干空气质量与水量。在静止流场中，最高波数水汽扰动在一天后保留初幅的 0.606567，解析衰减因子为 0.606531；一阶分量保持原幅，逐步保存的中间层符合 Robert–Asselin 滤波公式。不含外加源项的 T5 三层双向风扰动另行积分十天（900 秒步长）后，全球平均地面气压变化约 $1.52\times10^{-8}$ Pa，柱水量变化小于 $3\times10^{-14}$ kg/m²。这些数值描述数值算例；长期气候漂移、区域降水和天气预报技巧需要独立试验。

### 低分辨率长积分

T1 和 T2 网格分别只有 8 和 32 个格点。在这两种截断下可先把标量和向量谱变换制成小矩阵，把两阶段半隐式推进和物理增量的投影编译成机器码，省去逐次调用许多小 FFT 和 NumPy 算子的开销。矩阵来自标准网格本身，垂直质量通量、示踪物限制和地形项使用相同方程；返回的复数谱数组可交给普通动力核继续积分。加速入口针对分步耦合所用的单步预测–校正器。带地形的 T1、T2 三层算例逐步对照五个格点物理场，再加入四项物理增量并推进六个耦合步。安装 Numba 后可运行下列测试。[加速实现](../learning_gcm/fast_primitive.py) · [数值等价检验](../tests/test_fast_primitive.py)

    python -m unittest discover -s tests -p test_fast_primitive.py -v
