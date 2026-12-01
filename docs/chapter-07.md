# 第七章　让多个进程推进同一个大气

第三至六章的每次试验有自己的初值和时间轴。这里让多个 MPI 进程使用同一初值、计算同一个动力时间步。每个高斯纬圈的经度 FFT 可独立完成，各个纬圈又分别为全球球谐系数贡献一部分积分。分工从这一处进入第二章的多层动力核。[并行实现](../learning_gcm/parallel.py) · [教程 §7.1](https://sunmoumou1.github.io/PlaSiC/tutorial/7-parallel/7.1-mpi-parallel-basics/)

## 一个正变换和一个逆变换

设 $j$ 为从南到北的高斯纬圈索引，$w_j$ 为权重，$B_r$ 是编号 $r$ 的进程负责的纬圈。先在本进程的纬圈做经度 Fourier 变换，得到 $F_{jm}$。每个进程随后仅对自己的纬圈累加，最后用 MPI 的 Allreduce 对同一谱系数的各个部分求和。

$$
C_{ml}^{(r)}=\sum_{j\in B_r}w_j Q_l^m(\mu_j)F_{jm},\qquad
C_{ml}=\sum_r C_{ml}^{(r)} .
$$

向量通量的散度正变换也在各自纬圈上累加东西项和南北项，一起归约。逆变换时，所有进程已有完整谱系数。每个进程仅计算 $j\in B_r$ 的 $\sum_lQ_l^m(\mu_j)C_{ml}$，再对经度做实数逆 FFT。Allgatherv 按纬圈起始位置把各段回填到完整的格点场。数个垂直层作为一批处理。各进程必须按相同顺序进入这些集合操作。[向量风和权重推导](math-appendix.md)

T5 有 8 个纬圈。2 个进程各管 4 圈；3 个进程按 3、3、2 圈划分，起始下标为 0、3、6。进入谱空间，每个 $(m,l)$ 对应的整列大气又可独立求解。模式把所有 $0\le m\le l\le T$ 的模态连续分块，按各自的 $l$ 做半隐式矩阵乘法，再用 Allgatherv 拼回复数谱数组。T5 的 21 个模态分给两个进程时为 11、10，分给三个进程时各 7。非线性格点乘积在各进程的完整格点数组上计算，每个进程均要容纳全部状态；并行收益取决于两次变换和通信的相对开销。PlaSiC 的参考实现还为邻接纬圈操作提供边界交换。[串行时间步](../learning_gcm/primitive.py)

## 运行和核对

从仓库根目录启动。Linux 或 Windows 的 WSL2 可在独立的 Python 环境中安装 mpi4py 及 MPICH，然后用同一环境中的启动器和解释器运行：

    python -m pip install -e . mpi4py mpich
    mpiexec -n 2 python -m learning_gcm.parallel --truncation 5 --levels 3 --steps 24 --dt 600
    mpiexec -n 3 python -m unittest discover -s tests -p test_parallel.py -v

原生 Windows 也可安装 Microsoft MPI 的运行时，再在项目的 Python 环境中安装 mpi4py，用提供的 mpiexec 启动。Python、MPI 动态库与启动器应属于同一套可相互识别的环境。[mpi4py 安装说明](https://mpi4py.readthedocs.io/en/stable/install.html)

比较程序从有纬向切变、温度和湿度扰动的三层大气开始，并行计算完成后在 0 号进程再跑同一串行算例，逐格比较 5 个物理场。输出记录每个进程的纬圈数和谱模态数、两种计算的墙钟时间与各场最大绝对误差。风、温度、比湿和地面气压的通过阈值分别是 $10^{-8}$ m/s、$10^{-8}$ K、$10^{-12}$ kg/kg、$10^{-6}$ Pa。进程数改变会改变浮点求和顺序。这个四小时试验检验分工、集合通信和完整时间步；小网格的一次计时无法估计高分辨率的并行效率。

下表是同一台 Windows 电脑在 WSL Ubuntu 24.04、MPICH、每进程一个 BLAS 线程下的实测最大绝对误差。T5、3 层、24 个 600 秒步长，两种分块均通过。

| 进程数 | $u$（m/s） | $v$（m/s） | $T$（K） | $q$（kg/kg） | $p_s$（Pa） |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | $1.38\times10^{-14}$ | $2.09\times10^{-14}$ | $5.68\times10^{-14}$ | $8.67\times10^{-19}$ | 0 |
| 3 | $2.93\times10^{-14}$ | $3.52\times10^{-14}$ | $5.68\times10^{-14}$ | $3.47\times10^{-18}$ | $4.37\times10^{-11}$ |
