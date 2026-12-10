# learning-gcm

跟着 [PlaSiC Online Tutorial](https://sunmoumou1.github.io/PlaSiC/tutorial/) 从一层旋转大气写到大气、陆地、冰与海洋的耦合模式。动力、物理过程、实验程序和桌面界面在本仓库独立实现。PlaSiC 单独运行，用于核对设计和结果。[上游对照记录](docs/reference.md)

## 大气科研实作

[从研究目录开始](research/README.md)，包含Lorenz-96 资料同化、五个气候与天气实验，以及基于本模式和真实观测的进阶研究。可直接阅读[八页导读](research/atmospheric-research-projects/guide/research-guide.pdf)，或从[南京探空编程练习](research/atmospheric-research-projects/challenge/README.md)开始。

## 在 Windows 跑出第一个结果

用有仓库访问权的 GitHub 账号克隆，或下载 ZIP 并解压。在仓库目录打开 PowerShell。安装了 uv 后运行下面三行即可；uv 会按锁文件准备 Python 环境。模式的基本运行只依赖 NumPy。

~~~powershell
uv run --locked python -m learning_gcm --case rossby --steps 96 --dt 900 --out runs/wave
uv run --locked python -m learning_gcm.experiments run --case control --days 2 --out runs/two-days
uv run --locked python -m learning_gcm.experiments run --restart runs/two-days/restart.npz --days 2 --out runs/continued
~~~

第一条命令算一个 Rossby 波向西移多远。第二条启动有温度、水汽、海洋和冰的耦合模式。第三条读回存档，再积分两天。每次选择新的输出目录。耦合结果含逐时段全球诊断 diagnostics.csv、末时刻格点场 fields.npz、可复制到另一台电脑的 restart.npz，以及记录参数和日期的 summary.json。已有 Python 3.11 或更高版本也可在虚拟环境运行 `python -m pip install .`，随后省略 `uv run --locked`。

## 按教程逐章阅读

| 章 | 在这里能做什么 |
| --- | --- |
| [1 使用指南](docs/chapter-01.md) | 跟踪一层波动的一个时间步；用解析解验算 Rossby 波相速 |
| [2 动力核心](docs/chapter-02.md) | 从静力原始方程推到球谐变换、σ 层、半隐式重力波、蛙跳与滤波 |
| [3 大气物理](docs/chapter-03.md) | 计算辐射、湍流、凝结与雨；检查热量和水汽收支 |
| [4 地表耦合](docs/chapter-04.md) | 让土壤、地表水、冰和三层海洋交换能量与淡水 |
| [5 时钟与太阳](docs/chapter-05.md) | 使用两种历法，求解轨道与日照，用全球平均短波验算 |
| [6 实验](docs/chapter-06.md) | 检查性能、历史与理想化 CO₂ 实验、存档、T42 冷启动和三次十天预报 |
| [7 MPI 并行](docs/chapter-07.md) | 多进程分摊纬圈，比较完整时间步与串行解的差异 |
| [8 桌面应用](docs/chapter-08.md) | 运行或停止积分，回放温度、湿度、风场，切换高度并旋转地球 |
| [9 数学和编程附录](docs/chapter-09.md) | 核对矩阵、向量球谐与高斯权重；编译 C 算例，查物理常数 |

### 实验记录

- [历史与理想化 CO₂](docs/long-runs.md) 记录真实积分的分辨率、初态、时间范围和相对于配对对照的变化。
- [ERA5 与 T42](docs/experiment-data.md) 列出下载命令、来源和单位，保存逐日模式误差、持续性预报误差与有效面积。[一键复算天气个例](docs/chapter-06.md#66-由-era5-初始化的十天预报)
- [第一章对照](docs/reference.md) 记录独立运行的上游 PlaSiC T21、10 层、一个模式日。
- [与 PlaSiC 的逐项对照](docs/plasic-comparison.md) 区分上游教程公布的结果、本机独立运行与本项目的计算。

上排是 T2 最低空气层相对同年、同初态对照的温度变化。下排比较 T21 直接起报与持续性预报，零线以下表示该时效的模式误差更小。[重画此图](tools/plot_experiments.py)

![两种气候强迫的长期增温，以及三个 ERA5 个例随预报时效变化的误差差值](docs/experiments/overview.png)

![单层 Rossby 波初态和 24 小时后的相对涡度场](docs/rossby-wave.png)

## 在本机验证和打开界面

~~~powershell
uv run --locked python -m unittest discover -s tests -v
uv run --locked --extra studio python -m learning_gcm.studio
~~~

可选组件按用途安装。studio 用于 Qt 窗口，longrun 用于编译加速的长积分，inputs 用于准备外部数据，mpi 需要另装兼容的 MPI 运行时，plots 用于重画诊断图。核心数组的时间单位为秒，温度为 K，气压为 Pa，比湿为 kg/kg。参数化与分辨率的选择会影响模拟气候和预报误差，第六章列出了每个案例的设置。

仓库 Actions 页面的 **Verify tutorial** 可以手动触发 Windows 回归、Linux MPI 和 C 算例。全套长气候试验与 ERA5 数据下载由第六章的本地命令执行。
