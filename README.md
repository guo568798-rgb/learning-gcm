# learning-gcm

按 [PlaSiC Online Tutorial](https://sunmoumou1.github.io/PlaSiC/tutorial/) 的章节顺序学习怎样编写大气环流模式。本仓库用 Python 和 NumPy 独立实现动力学；上游 PlaSiC 作为单独的对照程序，有自己的源码和许可证。

**第一章的问题是：如果让一个波在旋转的地球上走一天，我们能否算对它往哪边走、走多远？** 当前实现是一层、无辐散、无摩擦的正压大气，用球谐函数表示全球相对涡度。它已经可以积分、诊断和续跑。三维温度、垂直运动、水汽与降水留给后续章节。

![同一色标下的初始相对涡度与 24 小时后的结果。波峰向西移动 36.1 度。](docs/rossby-wave.png)

## 运行第一个实验

在仓库根目录运行。需要 Python 3.11 或更新版本。使用 uv 时会从锁文件安装 NumPy。

```sh
uv run --locked python -m learning_gcm --case rossby --steps 96 --dt 900 --out runs/day1
uv run --locked python -m unittest discover -s tests -v
```

已有 Python 和 NumPy 的环境也可以把命令开头的 `uv run --locked` 去掉。默认网格为 T21，32 个高斯纬度、64 个经度，时间步长为 900 秒。每次运行请选一个新的输出目录。

| 输出 | 可以检查什么 |
| --- | --- |
| `summary.json` | 积分时长、波峰位移、涡度相对均方根误差、守恒量的相对变化 |
| `fields.npz` | 经纬度、初末涡度场、最终的东西风与南北风；包含单位的数组名可以用 NumPy 查看 |
| `diagnostics.csv` | 初始时刻及每一步的全球平均动能、绝对涡度平方的一半的全球平均值、全球平均相对涡度、最大风速 |
| `restart.npz` | 当前谱系数、模式时间、初值类型、截断阶数和行星参数，用于精确续跑 |

双波实验可以检验非线性相互作用。第三条命令使用可选的 Matplotlib 重画上图。

```sh
uv run --locked python -m learning_gcm --case interacting --out runs/two-waves
uv run --locked python -m learning_gcm --restart runs/day1/restart.npz --steps 96 --out runs/day2
uv run --with matplotlib python tools/plot_run.py runs/day1 --out runs/day1/vorticity.png
```

## 按教程阅读

| 教程顺序 | 仓库里的对应工作 |
| --- | --- |
| §1.1 先运行 | 自写单层模式和上游三维 PlaSiC 各跑一个模式日，分别保存结果。[上游对照记录](docs/reference.md) |
| §1.2 一个时间步 | 追踪相对涡度如何变成风、风如何输送绝对涡度，以及时间积分如何更新状态。[数值说明](docs/chapter-01.md) |
| §1.3 状态变量 | 区分需续存的预报量和可以重算的诊断量，核对变量的单位与数组形状。[状态表](docs/chapter-01.md#状态和单位) |
| §2 动力核心 | 下一步从控制方程开始，将当前无辐散的一层推广到含辐散、温度和气压的多层干大气；随后验证垂直离散、重力波和时间积分。 |

源码入口为 [dynamics.py](learning_gcm/dynamics.py)，运行与续跑由 [命令行入口](learning_gcm/__main__.py) 处理。球面正压方程与谱方法的推导可参阅 [NOAA/GFDL 的正压涡度方程讲义](https://www.gfdl.noaa.gov/wp-content/uploads/files/user_files/pjp/barotropic.pdf)。
