# 球面急流的短波峰能经受加密网格吗？

先打开本目录的 **report.html**。它可以离线显示比较图、波数扫描、谱延拓检验与同一急流的局地 Eady 尺度。研究对象、无扰动基本流和三个原核心文件的固定版本与上一级实验相同。

## 核心发现

五层原始方程的无耗散短波峰在 T12、T16、T20、T24、T32、T40、T48 分别取 m=8、11、14、17、23、29、34。较高网格的候选波数抽查扩展至 T96。以 T48 为例，m=34 的扰动风动能有 99.7% 落在总阶 ℓ>0.8T 内。保留原有模态的系数并补零到 T72，新增自由度立即获得相当于初始风幅 1.15 倍/天的风加速度。

在所有网格上保持总阶 ℓ=20 的振幅衰减率为 1 天⁻¹ 时，五层 T20—48 都以 m=8 最快；九层 T20、32、40 同样如此。T48 的这一模态延拓到 T72 后，新增自由度的风加速度降至约 1.6×10⁻¹¹ 倍/天。将 ℓ=20 阻尼减弱至 0.1 天⁻¹，会选择更短的波长。这说明耗散强弱影响答案，跨网格对比首先要保持算子物理系数一致。维持截断处衰减率不变会系统改变物理系数。

在 T40、九层的无耗散计算中，谱尾支 m=31 略胜天气尺度支。单一网格上“最快”的标签可能只代表两支的相对次序。这些证据可以识别短波峰的截断敏感性，无法单独证明其为纯数值伪模，也不能识别连续原始方程中真实最快波。这里只比较瞬时正则模态，未测试非模态暂态放大。

## 运行

需要 Python 和 NumPy。从本目录运行。首次获取上游后三个文件均可离线使用。已有原核心时，将路径改为相应检出目录即可。输出目录可统一传入 `--out rebuilt`，其中 `describe.py` 用 `--results rebuilt --out rebuilt/report.html`。

```shell
python ../upstream.py ../../gcm-source --fetch
python sweep.py --source ../../gcm-source --jobs 2
python high_scan.py --source ../../gcm-source --jobs 2
python vertical_scan.py --source ../../gcm-source --jobs 2
python peaks.py --source ../../gcm-source --jobs 2
python prolong.py --source ../../gcm-source --jobs 2
python eady.py --source ../../gcm-source
python validate.py --source ../../gcm-source
python describe.py
```

`sweep.py --quick` 可以先检验三个波数。首项完整计算与两组补充扫描可以独立运行。生成 peaks 需要完整 scan.csv；生成 prolongation 需要 peaks.csv。验证默认使用主实验已附的 ../results/spectra.csv 和 shortwave.csv 作交叉参考。

| 文件 | 内容 |
|---|---|
| results/scan.csv | 10 种水平/垂直网格与 4 种扩散；每组从 m=1 扫到 T，共 1136 个谱问题 |
| results/high_scan.csv、vertical_scan.csv | 115 个补充无耗散候选，仅代表所测波数，最大 T96、17 层分别测试 |
| results/peaks.csv | 40 次完整扫波的最快模态、动能的球谐阶分布、局地结构和近相速风速指标 |
| results/prolongation.csv | 将 20 个原模态嵌入更高截断，比较新旧总阶上的解析切线风倾向 |
| results/eady.csv | 39.23°N 实际基本流的层厚、切变、稳定度、罗斯贝变形半径、Eady 预测 |
| results/validation.json | 原核心随机方向差分检验、与母实验重合的增长率比较、全矩阵比较与覆盖率 |

## 两种独立求导路径

主实验直接扰动上游的完整非线性三维倾向并作中心差分。本实验的 tangent.py 用轴对称背景手工推导固定 m 的一阶方程。风、涡度、散度、温度、地面气压、界面质量通量和静力位势都保留。若 B 表示 m 对应的纬度球谐基，一个谱系数列的经向场是 Bx，纬向导数是 imBx。高斯权重用于把线性化通量投回谱空间，由此只在纬度和 σ 层上计算，避免重复三维差分。复线性矩阵的最大实部给出每个 m 的最快振幅增长率。

对耗散实验，向每个预报变量的相同总阶减去 $D_\ell=r[\ell(\ell+1)/(\ell_r(\ell_r+1))]^4$ 每天。总阶 0、1 保持原核的豁免。扰动仍可以交换能量，固定纬向基本流相当于在 m=0 施加恰好抵消基本流扩散的外强迫。这里没有让未补偿的基本流长时间缓慢扩散。若复现带耗散的非线性实验，应明确是否维持同一背景。

## 空间延拓与临界层指标

同一 m 的扰动动能按各层厚度乘以 $(|\zeta_\ell|^2+|\delta_\ell|^2)/[\ell(\ell+1)/a^2]$ 求和。将粗模态 v 原样补零到 H=min(2T,T+24)，计算细网格残差 $J_H v-\lambda_Tv$。新解析总阶 ℓ>T 上起初没有风，在那里测得的加速度是对原模态可迁移性的直接检验。该诊断采用风动能范数；未把温度或地面气压量纲混入风范数。

局地相速为 $c(\varphi)=-\operatorname{Im}(\lambda)a\cos\varphi/m$。报告给出落在 $|U-c|<2$ m/s 格点的风动能比例。阈值和垂直分辨率会影响该数值，增长模态具有复相速，真实临界层机制还需要更精细的位涡与通量诊断。

## 与课堂模式对接

Eady 理论取局地常 f、常层结、常切变、上下边界，并令扰动的局地经向波数为零。我们用位势高度算实际 H，用 $N^2=g\Delta\log\theta/H$ 估算层均层结，纬度固定在解析急流中心，最后把局地波长沿该纬圈换算为 m。对 σ=0.3—0.9，五层估计约 0.692 天⁻¹、4968 km、m=6.24。更薄的层段会改变变形半径。这个比较说明天气尺度分支的量级合理，不能用来反推出唯一峰值。此前的两层 Phillips 模型还要匹配层间变形尺度、垂直切变和 β 才能逐项对照。

[大学教材的 Eady 推导](https://www.atmosp.physics.utoronto.ca/people/pjk/aofd/aofd-toronto.pdf) 给出最快无量纲波数 1.61 和增长系数 0.31。上游 [learning-gcm 固定版本](https://github.com/guo568798-rgb/learning-gcm/commit/0aaaaf819a9c436fee6375aa2f7ea05de9fac78c) 仅用于运行和对照，不包含在本项目中。
