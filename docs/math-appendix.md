# 数学附录　从风场、矩阵和高斯格点回到模式代码

以下推导对应教程第 9.1–9.3 节。物理量使用国际单位，纬度 $\phi$ 向北增加，经度 $\lambda$ 向东增加。

## §9.1 每个总波数的半隐式矩阵

线性方程 $\partial_t X=L_lX$ 用中心格式积一个时段 $h$，得到 $A_lX_{\rm new}=b$，其中 $A_l=I-hL_l/2$，$b=(I+hL_l/2)X_{\rm old}$。非线性余项以显式方式加入右端。同一总波数 $l$ 所有纬向波数 $m$ 共用左端，固定时间步也可在不同时间层重复使用它。本项目的动力核在首次遇到一个步长时，为各 $l$ 缓存这个小矩阵的逆。一次性求解一个新系统时，可直接用带主元的 LU 分解求解 $Ax=b$。若 $PA=LU$，先解 $Ly=Pb$，再解 $Ux=y$；显式求逆相当于以单位阵各列为右端重复求解。[本项目动力核](../learning_gcm/primitive.py) · [教程 §9.1](https://sunmoumou1.github.io/PlaSiC/tutorial/9-appendix/9.1-matrix-inversion/)

考虑已缩放到相同量级的两个重力波变量。令 $L=\omega\begin{pmatrix}0&-1\\1&0\end{pmatrix}$、$c=h\omega/2$，则

$$
X_{\rm new}=\frac{1}{1+c^2}
\begin{pmatrix}1-c^2&-2c\\2c&1-c^2\end{pmatrix}X_{\rm old}.
$$

$c=1/2$ 和 $X_{\rm old}=(1,0)^T$ 给出 $(0.6,0.8)^T$。模长仍为 1；旋转角 $2\arctan c$ 体现了时间离散的相位误差。验证一般矩阵可计算无量纲残差 $\|Ax-b\|/(\|A\|\|x\|+\|b\|)$。若条件数很大，输入的微小误差仍会放大。本章测试同时检验这个手算解，以及实际三层矩阵各 $l$ 的 $A_l A_l^{-1}-I$。

## §9.2 一个风场如何得到两组谱系数

球面切向风可分解为 $\mathbf v=\nabla_h\chi+\hat{\mathbf r}\times\nabla_h\psi$。令 $a$ 为地球半径，$\chi$ 为速度势，$\psi$ 为流函数，两者单位都是 m²/s。东西、南北分量为

$$
u=\frac{\partial_\lambda\chi}{a\cos\phi}-\frac{\partial_\phi\psi}{a},
\qquad
v=\frac{\partial_\phi\chi}{a}+\frac{\partial_\lambda\psi}{a\cos\phi}.
$$

对整场取散度和旋度，得到 $D=\nabla_h^2\chi$、$\zeta=\nabla_h^2\psi$。球谐函数的拉普拉斯特征值是 $-l(l+1)/a^2$。故 $l>0$ 时，将 $D_l^m,\zeta_l^m$ 分别乘以 $-a^2/[l(l+1)]$ 可恢复两种势的谱系数。两个势各自加上常数并不改变风，因此模式将 $l=0$ 的势取零。教程以余纬向南及负的环向基写出变换；这里的流函数符号由上面的实际风分量确定。[教程 §9.2](https://sunmoumou1.github.io/PlaSiC/tutorial/9-appendix/9.2-mathematical-foundations-of-spat_to_shsphtor/)

数值上不必先在格点差分风。令 $\mu=\sin\phi$、$s=\sqrt{1-\mu^2}$，用经度 Fourier 系数记作下标 $m$，令 $Q=Q_l^m(\mu)$。对南北向通量的导数分部积分，风的弱形式投影为

$$
D_l^m=\frac1a\int_{-1}^{1}\left[imQ(u/s)_m-Q'(vs)_m\right]d\mu .
$$

极点上 $s=0$，有界切向速度的边界项消失。同式把 $(u,v)$ 换成 $(v,-u)$ 即得 $\zeta_l^m$。[风的变换与反演](../learning_gcm/primitive.py)

**手算一个非轴对称例子。** 取 $\chi=A\cos\phi\cos\lambda$、$\psi=B\sin\phi$，得到 $u=-(A/a)\sin\lambda-(B/a)\cos\phi$，$v=-(A/a)\sin\phi\cos\lambda$。这两种势都是一阶球谐函数，预期 $D=-2\chi/a^2$、$\zeta=-2\psi/a^2$。测试先从这两个风分量恢复散度、涡度，在格点上和解析场比较，再反演回东西风和南北风，能同时查出风向或曲率因子的错误。

## §9.3 高斯纬圈为什么不用等纬距

面积元为 $a^2\,d\lambda\,d\mu$。$N$ 点 Gauss–Legendre 积分采用普通勒让德多项式 $P_N$ 的零点 $\mu_j$；节点上权重为

$$
w_j=\frac{2}{(1-\mu_j^2)[P'_N(\mu_j)]^2},\qquad
\int_{-1}^{1}f(\mu)d\mu=\sum_{j=1}^{N}w_j f(\mu_j)
$$

对不超过 $2N-1$ 次的多项式等号成立。任意这样的多项式都能写成 $P_Ng+r$，其中 $g,r$ 次数均小于 $N$。第一项在所有节点为零，按正交性其积分也为零；余项由 $N$ 个节点上的插值确定。项目用 NumPy 的 Gauss–Legendre 例程建立节点、权重，以三项递推生成缔合勒让德函数。如果直接求根，可用 Newton 更新 $\mu\leftarrow\mu-P_N/P'_N$，导数由 $(1-\mu^2)P_N'=N(P_{N-1}-\mu P_N)$ 给出。[谱网格](../learning_gcm/dynamics.py) · [教程 §9.3](https://sunmoumou1.github.io/PlaSiC/tutorial/9-appendix/9.3-mathematical-foundations-of-gaussmod_kernels/)

**三点例子。** $P_3(\mu)=(5\mu^3-3\mu)/2$，节点从南到北依次为 $-\sqrt{3/5},0,\sqrt{3/5}$，权重为 $5/9,8/9,5/9$。它们的和为 2。对 $\mu^4$ 加权求和得到 $2(5/9)(3/5)^2=2/5$，恰好是解析积分。全球平均须再乘 $1/2$ 并取纬圈上的经度平均。

对固定的 $m$，模式采用包含 Condon–Shortley 相位的归一化基

$$
Q_l^m=\sqrt{\frac{(2l+1)(l-m)!}{2(l+m)!}}\,P_l^m,\qquad
\int_{-1}^{1} Q_l^mQ_j^m\,d\mu=\delta_{lj}.
$$

这里 $P_l^m$ 已含 $(-1)^m$。固定 $m$ 的乘积是次数不超过 $l+j$ 的多项式，因此在足够多的高斯节点上离散内积也给出单位阵。全球常数场 1 的唯一非零系数是 $\sqrt 2$，因为 $Q_0^0=1/\sqrt2$；物理风的导数要保留 $\cos\phi$ 和 $a$。可以在仓库根目录运行以下测试，独立检验矩阵残差、向量反演、权重、正交性和导数。

    python -m unittest discover -s tests -p test_math_appendix.py -v
