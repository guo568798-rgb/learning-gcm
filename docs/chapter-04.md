# 第 4 章　陆面、海冰与海洋耦合

## 4.1 一个耦合步

在同一网格上，先读取当前的陆面或海表温度、可蒸发水量和反照率，再用第 3 章计算同一时间窗中的地表热通量 $Q_{\rm surf}$、降水 $P$、蒸发 $E$ 和风应力。向下净热通量取正。大气已获得的热量同时从地表扣除，陆面或海洋接收剩余能量。下一步辐射用更新后的温度和冰量。理想化海陆分布由经纬度确定，也可在初始化时传入海陆掩膜与海温。所有海洋层都以零流速启动。[教程 4.1](https://sunmoumou1.github.io/PlaSiC/tutorial/4-model-and-coupling/4.1-how-the-spheres-are-coupled/)

## 4.2 陆地蓄热、冻融与径流

上、下两层土壤的单位面积热容量分别为 $2.0\times10^6$ 和 $1.2\times10^7\ {\rm J\,m^{-2}\,K^{-1}}$，用 $G=5(T_s-T_d)$ W m⁻² 表示层间向下传热。交换步骤按两个热库的温差指数衰减求解，两层获取的能量互为相反数。表层焓写成

$$
\mathcal H_l=C_s(T_s-273.15)-L_fM_l,\qquad
\Delta\mathcal H_l=Q_{\rm surf}\Delta t-\int G\,dt .
$$

$M_l$ 是单位面积冻水质量。在冰水并存时温度停在 273.15 K。水桶储存液态与冻结的全部水，增加 $(P-E)\Delta t$，液态存量超过 150 kg m⁻² 后产生径流。径流水量按海洋面积均匀分配，在全陆地实验中仅存入径流累计量。表面冻水增多时反照率从 0.22 向 0.62 过渡。教程中的五层土壤与独立积雪，在这里合并为两层土壤和一个具有冻融潜热的水库。[教程 4.2](https://sunmoumou1.github.io/PlaSiC/tutorial/4-model-and-coupling/4.2-land-surface-module/)

## 4.3 海洋结冰消耗多少能量

海冰由质量 $M_i$ 表示，冻结温度取 $T_f=271.35$ K，$L_f=3.34\times10^5$ J kg⁻¹。先进行海洋内部热输送，再合并混合层显热、旧冰的潜热和大气强迫

$$
\mathcal H_o=\rho_o c_o h_1(T_1-T_f)-L_fM_i+Q_{\rm surf}\Delta t,\quad
M_i'=\max(0,-\mathcal H_o/L_f),\quad
T_1'=T_f+\frac{\max(0,\mathcal H_o)}{\rho_o c_o h_1}.
$$

处于冰点的海水连续失热 100 W m⁻² 一小时，应形成 $360000/L_f\approx1.078$ kg m⁻² 海冰。回补同量热后正好融完。有效冰覆盖比例取 $\min(M_i/200,1)$，把海洋反照率从 0.07 增至 0.60。此处采用等温冰，没有单独的冰面温度、冰内导热或海冰漂移。[教程 4.3](https://sunmoumou1.github.io/PlaSiC/tutorial/4-model-and-coupling/4.3-sea-ice-module/)

## 4.4 有限热容量的混合层

最上层海洋厚度为 50 m，$\rho_o=1025\ {\rm kg\,m^{-3}}$，$c_o=3990\ {\rm J\,kg^{-1}\,K^{-1}}$。在无冰、内部输送为零时，$\Delta T_1=Q_{\rm surf}\Delta t/(\rho_o c_o h_1)$。以上述 100 W m⁻² 加热一小时，海温仅升高约 0.00176 K。混合层就是三层海洋的最上层，它的热量只累计一次。PlaSiC 在平板海洋与独立的三维海洋之间传递深海热通量。[教程 4.4](https://sunmoumou1.github.io/PlaSiC/tutorial/4-model-and-coupling/4.4-slab-ocean/)

## 4.5 三维海洋如何搬运热和盐

三层厚度 $h=(50,150,500)$ m。每个湿格点、每层存储温度 $T$、盐度 $S$ 和水平流速 $(u,v)$。盐度单位 g kg⁻¹。线性状态方程给出的相对密度异常为

$$
b=\rho'/\rho_o=-2.0\times10^{-4}(T-278)+7.6\times10^{-4}(S-35).
$$

静力积分给出各层中心的动压 $p'_k/\rho_o=g(\sum_{j<k}h_jb_j+h_kb_k/2)$。水平压力梯度和顶层风应力产生流速，加上科氏旋转与十天时间尺度的阻尼。每个水柱投影到深度平均水平流速为零的子空间，逐层水平体积通量散度据此能从上往下诊断界面垂直流量。此刚盖近似省略正压流、自由海面和水平动量平流。

对任一示踪物 $X=T,S$，体积为 $V$ 的格点按 $V\Delta X=-\Delta t\sum_{\rm faces}F_X$ 更新。每个面的输送量采用同一公共体积流量乘以上风值，再加水平 $300\ {\rm m^2\,s^{-1}}$ 与垂直 $10^{-5}\ {\rm m^2\,s^{-1}}$ 的扩散通量。海陆与极点封闭，经度周期连接。步长按水平、垂直总交换量细分，使单子步交换比例小于等于 0.75。重水在上时，按层厚混合温盐，保持全柱积分。

海洋层体积固定。淡水通过虚拟盐通量表示，令 $F_w=(P-E)\Delta t+R-\Delta M_i$，则 $\Delta S_1=-35F_w/(\rho_o h_1)$。因此降水和融冰稀释海水，冻结导致排盐。实际海面高度和作为质量库的海水淡水量属于此近似的边界。底部为均匀 700 m 深度，无真实海底地形。[教程 4.5](https://sunmoumou1.github.io/PlaSiC/tutorial/4-model-and-coupling/4.5-three-dimensional-ocean/)

## 检验

运行第 3 章的测试命令即可检查同一步的大气—地表能量交换、海冰冻融往返、陆面径流入海的盐度响应。在有海岸、非均匀温盐和随机流速的封闭盆地，还分别积分每个湿格点的 $Ah_kT_k$ 与 $Ah_kS_k$，检查全洋守恒、深层示踪物确实变化及均匀示踪物保持均匀。

[地表代码](../learning_gcm/surface.py) · [三维海洋代码](../learning_gcm/ocean.py) · [守恒测试](../tests/test_earth_physics.py)
