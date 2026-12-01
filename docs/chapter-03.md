# 第 3 章　大气物理参数化

第 2 章求解格点尺度的运动。一个网格内可以同时存在云、雨和湍流，第 3 章把这些未分辨运动对层平均温度、湿度和风的影响写成可检验的收支。下面记录本项目实际采用的公式和近似。[教程 3.1](https://sunmoumou1.github.io/PlaSiC/tutorial/3-parameterizations/3.1-why-parameterization/)

## 3.2 地表和最低大气层交换什么

以 $k$ 表示自顶向下的层号。层中点气压为 $p_k=\sigma_k p_s$，单位面积空气质量为 $m_k=p_s\Delta\sigma_k/g$。先将最低层温度按干绝热关系换算到地表气压，得到 $\theta_a=T_a(p_s/p_a)^{R_d/c_p}$。以地表温度 $T_s$ 计算饱和比湿。向上感热、水汽通量及大气作用于地表的应力为

$$
H=c_pD(T_s-\theta_a),\qquad
E=D[q_s(T_s,p_s)-q_a],\qquad
\boldsymbol{\tau}=D\mathbf u_a .
$$

交换质量速率 $D=\rho_a C_D\sqrt{u_a^2+v_a^2+1}$，$C_D=0.0014$，并限制为每步最多交换半层质量。陆地蒸发还受未冻土壤水约束。负 $E$ 代表结露。最低层得到 $H$ 和 $L_v E$，地表失去相同的热量。教程进一步从粗糙度和理查森数推导稳定度修正，并处理摩擦生热。本项目采用常数交换系数，热量收支检验仅针对热力与水汽过程。[教程 3.2](https://sunmoumou1.github.io/PlaSiC/tutorial/3-parameterizations/3.2-surface-fluxes/)

## 3.3 水平与垂直混合

动力核在谱空间耗散小尺度扰动。独立气柱实验另可启用水平扩散，计算每对相邻格点之间的交换，再把同一通量分别加到受体和从供体扣除。以 $A$ 为格点面积、$\ell$ 为公共边长度、$d$ 为中心间距，面通量取 $K\ell\min(m_i,m_j)(X_i-X_j)/d$。默认 $K=10^4\ {\rm m^2\,s^{-1}}$。扩散自动分子步，耦合运行默认使用动力核的谱耗散。

垂直交换对相邻层的动量和水汽施加相反增量，差值按 $1-\exp(-\Delta t/\tau)$ 的比例衰减。热量交换使用质量加权的中性温度剖面，满足 $m_u\Delta T_u+m_l\Delta T_l=0$。背景交换在低层较快，发生静力不稳定时增加一个两小时调整率。PlaSiC 的垂直扩散还包含依赖切变的混合长度和隐式三对角求解。[教程 3.3](https://sunmoumou1.github.io/PlaSiC/tutorial/3-parameterizations/3.3-horizontal-and-vertical-diffusion/)

## 3.4 由辐射通量得到加热率

以相对湿度诊断云量 $c_k=\operatorname{clip}[(q/q_s-0.8)/0.2,0,1]$。每层的长波发射率和短波吸收率均取 $1-\exp(-\tau)$，其中

$$
\tau_{\rm LW}=\Delta\sigma[1.25(C/280)^{0.18}+45q+2c_k],\qquad
\tau_{\rm SW}=\Delta\sigma(0.12+2q+0.08c_k).
$$

$C$ 以 ppm 计。这些系数是独立教学设定。顶部先反射入射短波的 $0.05+0.28\max c_k$。短波向下穿透各层，在地表按反照率反射后向上传输。长波中，每层向上和向下分别发射 $\epsilon_k\sigma_{\rm SB} T_k^4$。上下界面净向下通量之差给出层加热，除以 $m_kc_p$ 得到 $\mathrm{K\,s^{-1}}$。这一灰体近似把波段结构合并，教程则有独立波段、气体吸收和云散射计算。[教程 3.4](https://sunmoumou1.github.io/PlaSiC/tutorial/3-parameterizations/3.4-radiation-parameterization/)

## 3.5 湿对流、凝结和降水

相邻两层若满足 $T_l(p_u/p_l)^\kappa>T_u$ 就启动对流调整。下层相对湿度超过 70% 时取有效湿指数 $\kappa=0.16$，其余情况取干空气的 $R_d/c_p$。液面饱和比湿采用 $q_s=0.622e_s/(p-0.378e_s)$，$e_s=611.2\exp[17.67(T-273.15)/(T-29.65)]$ Pa。

调整气柱从上往下计算。对每层求凝结量 $x$，使 $q-x=q_s(T+L_vx/c_p,p)$。暖湿空气凝结后升温，雨通过下方干空气时可以蒸发并降温，每步蒸发量受上方来雨限制。到达底边的液态水累计量除以步长就是降水率。教程中的 Kuo 深对流和独立浅对流、云微物理等过程，在本项目中由上述局地调整近似，未用于估算云顶或降水粒径。[教程 3.5](https://sunmoumou1.github.io/PlaSiC/tutorial/3-parameterizations/3.5-moist-convection-and-precipitation/)

## 检验

从仓库根目录运行下列命令。测试逐列核对辐射通量，以及雨滴再蒸发时的 $c_pT+L_vq$。对完整物理步，面积平均后应有 $\sum_k m_k(c_p\Delta T_k+L_v\Delta q_k)/\Delta t+Q_{\rm surf}=N_{\rm TOA}$ 和 $\sum_k m_k\Delta q_k/\Delta t=E-P$。开启水平扩散时用全球积分，单个格点还与邻格交换。

~~~powershell
python -m unittest discover -s tests -p test_earth_physics.py -v
~~~

[参数化代码](../learning_gcm/physics.py) · [收支测试](../tests/test_earth_physics.py)
