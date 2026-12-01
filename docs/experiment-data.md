# 第 6 章实验数据与检验

## 三次十天预报

采用教程中的三个 00 UTC 起报时刻，分别为 2020 年 1 月 15 日、7 月 15 日和 9 月 1 日。每次用 ERA5 构造本模式的初值，然后独立积分十天。每隔 24 小时取对应时刻的再分析检验。第三例覆盖西北太平洋台风美莎克活动期间，本实验检验全球场，台风路径和强度另需区域诊断。[教程初值与日期配置](https://github.com/sunmoumou1/PlaSiC/blob/6f37122ee3039939483eca08f72f070d206efac2/experiments/forecast_era5/scripts/common.py)

大气来自 WeatherBench 2 的 ERA5 历史归档，含 6 小时间隔、13 个等压面和 64×32 经纬网格。读取起报时的风、温度、比湿、地面气压、近地气温、地形位势和陆地面积分数。粗网格归档的海温存在整场缺值，故从同一时刻的 ARCO-ERA5 原始 0.25° 网格读取海温，重映射时仅使用海洋有效值。土壤两层用当时的 2 米气温初始化，深海温盐等缺少实况的量使用本模式默认值。三个短期个例均固定 CO₂ 为 414 ppm。[WeatherBench 2 数据说明](https://weatherbench2.readthedocs.io/en/latest/data-guide.html) · [ARCO-ERA5 数据说明](https://github.com/google-research/arco-era5)

1. 在球面的 $\mu=\sin\phi$ 和经度方向用格点单元交叠面积作加权平均。高斯网格的纬向面积边界由高斯积分权重的累积和给出。各列以 $p_k=\sigma_k p_s$ 在 $\ln p$ 上线性插值；超出 ERA5 输入层范围的初始层取最近层值，再投影至模式可表示的球谐波。
2. 比较 500 和 850 hPa 温度、850 hPa 风的东西及南北分量、700 hPa 比湿、地面气压、500 hPa 位势高度，以及 850 hPa 风矢量。矢量风误差采用东西、南北两分量平方误差之和，比湿从 kg/kg 换算为 g/kg。温度、湿度和风都按模式完整层间的 $\ln p$ 插值。位势高度从模式地形向上积分 $Z(p)=g^{-1}[\Phi_s+R_d\int_p^{p_s}T\,d\ln p]$，与动力核心采用相同的干静力关系。ERA5 的位势除以同一重力加速度后参与比较。
3. 对实况，先剔除源网格当地形以下的值，再重映射。只在起报和验证时刻均处于地面以上、且模式有可用预报的目标格点评分。使用 --compare 时，直接起报、松弛起报与持续性预报都在三者有效格点的交集上评分，共享真值和权重。若 $w_j$ 表示高斯纬向面积权重，则 $\mathrm{RMSE}=\sqrt{\sum_{i,j\in M}w_j(f_{ij}-a_{ij})^2/\sum_{i,j\in M}w_j}$。持续性预报在所有时效保持起报时的等压面分析。
4. 各结果保存了起报到第十天的 UTC 时刻、实际参与格点数和面积比例。零时效的模式误差包括垂直插值、谱截断和静力诊断误差。个例的验证资料只用于评分。

第二组实验在起报前 12 小时启动，使用 $t_0-12$、$t_0-6$ 和 $t_0$ 的真实分析，在线性插值的逐小时目标间积分。每小时按 $x_{new}=x_f+(1-\exp(-\Delta t/\tau))(x_a-x_f)$ 松弛。大气时间尺度为 1 小时，土壤温度与混合层海温的时间尺度为 24 小时，顶层大气自由演化。起报时关闭松弛，未来十天自由积分。上游默认 T85/L25，使用更细的目标资料并加密输出；这里采用 T21/L8、32×64 网格、每步 1200 秒、每天验证一次。上游另给出 2 米气温与降水 SEEPS。本模式从地表与最低层的位温廓线诊断 2 米空气温度，并用独立的逐日 ERA5 分析检验。[2 米气温方法与三例成绩](near-surface.md) 降水检验另读取 WeatherBench 2 的逐格 24 小时累计量及 1990–2019 年干日概率和湿阈值。[降水数据与 SEEPS](precipitation-data.md) [原教程的预报设计与检验表](https://github.com/sunmoumou1/PlaSiC/blob/6f37122ee3039939483eca08f72f070d206efac2/docs-site/docs/tutorial/6-experiments/6.6-era5-initialized-10day-forecasts.md)

在仓库根目录运行以下命令。数据和提前 12 小时的分析下载后合计约 254 MB 缓存，后续运行可复用。直接初始化的三个预报输入文件各约 6 MB。

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
uv run --with numcodecs==0.16.6 python tools/prepare_experiment_data.py era5 --out runs/inputs
uv run --with numcodecs==0.16.6 python tools/prepare_experiment_data.py era5-spinup --out runs/inputs
uv run python tools/forecast_era5.py --compare --data runs/inputs --out runs/verification
uv run --with matplotlib python tools/plot_forecast_skill.py --data runs/verification --out runs/verification/forecast-rmse.png
```

### 第十天的实测误差

每格依次为直接起报、12 小时松弛起报和持续性预报的面积加权 RMSE。两个模式预报均使用 720 个时间步；松弛组在起报前另有 36 步。

| 起报日（UTC） | 850 hPa 气温（K） | 850 hPa 矢量风（m/s） | 500 hPa 位势高度（m） |
| --- | ---: | ---: | ---: |
| 2020-01-15 | 5.73 / 5.55 / 4.47 | 8.34 / 8.28 / 9.23 | 133.11 / 130.24 / 100.15 |
| 2020-07-15 | 5.49 / 5.39 / 4.02 | 8.38 / 8.40 / 9.77 | 135.84 / 133.83 / 101.05 |
| 2020-09-01 | 6.17 / 6.18 / 4.38 | 8.60 / 8.54 / 9.88 | 152.14 / 150.87 / 112.16 |

三次预报在第十天的 850 hPa 矢量风均比持续性基线误差小，温度与位势高度均比该基线误差大。松弛降低了三例的第十天高度误差，对九月个例的 850 hPa 温度则略有增大。三个起报日不足以推断全年平均技巧。

![三个 2020 年起报日分别从 0 至 10 天的 850 hPa 气温和 500 hPa 位势高度均方根误差，含直接、松弛和持续性三条曲线。](experiments/forecast-rmse.png)

| 起报日 | 直接起报全记录 | 松弛起报全记录 |
| --- | --- | --- |
| 2020-01-15 | [冬季 · 直接](experiments/forecast-winter2020.json) | [冬季 · 松弛](experiments/forecast-nudged-winter2020.json) |
| 2020-07-15 | [夏季 · 直接](experiments/forecast-summer2020.json) | [夏季 · 松弛](experiments/forecast-nudged-summer2020.json) |
| 2020-09-01 | [美莎克 · 直接](experiments/forecast-typhoon2020.json) | [美莎克 · 松弛](experiments/forecast-nudged-typhoon2020.json) |

## T42 地表冷启动

上游固定版本中有八份 NetCDF4 地表文件。静态场各有一份记录，地表温度、背景反照率和海冰盖度各有 14 份记录，对应上年 12 月、本年 1 至 12 月和次年 1 月。读取时核对经纬度、时序端点和数据形状，把北至南的顺序转换为本模式的南至北。原始海冰盖度含超出 0 至 100 的值，初始化时除以 100 并限制到物理范围。[教程地表目录](https://github.com/sunmoumou1/PlaSiC/tree/6f37122ee3039939483eca08f72f070d206efac2/src/data/surface/T42)

一月的冷启动使用 64×128 高斯网格、T42、3 层，积分 4 步，每步 120 秒。地形位势和海陆掩膜进入动力与耦合计算，地表温度初始化海洋和两层土壤，海冰面积分数按本模式的满覆盖阈值 200 kg/m² 换算初始冰质量。粗糙度、冰川覆盖、背景反照率和土壤蓄水容量在结果中给出取值统计，当前物理方案对这些量采用自身参数化。陆地面积占比为 28.90%，一月地表温度场面积平均为 290.19 K。[冷启动记录](experiments/t42-cold-start.json)

```powershell
uv run --with h5py==3.16.0 python tools/prepare_experiment_data.py t42 --out runs/inputs
uv run python tools/t42_case.py --data runs/inputs/t42-surface.npz --out runs/verification/t42-cold-start.json
```

## 1850–2014 年 CO₂

每个纬度带的权重为 $w_b=(\sin\phi_{N,b}-\sin\phi_{S,b})/2$。先对 12 个 15° 纬度带加权为全球月均值，再以公历月份天数（含闰日）加权出年均。输入含每个源月份和纬度带的浓度，程序核对记录完整性后输出 165 年。1850 年为 284.3095 ppm，2014 年为 397.5382 ppm。CSV 源文件的 Git 对象为 `89a8ecaad546dad221cef706ec093c6f64e4bd52`，原始字节 SHA-256 为 `886a3d79f90c565a5b698314389a08ef95977466c112a4e6840abd8464d728d8`。[仓库内年均表及许可](../data/README.md) · [历史浓度方法，Meinshausen 等（2017）](https://gmd.copernicus.org/articles/10/2057/2017/)

```powershell
uv run python tools/prepare_experiment_data.py co2 --out runs/inputs
```

## 来源与使用条款

ERA5 由 ECMWF 为 Copernicus Climate Change Service 制作。预报评分使用经修改的 Copernicus Climate Change Service 信息，资料年份为 2020 年。欧盟委员会和 ECMWF 对使用这些信息的结果不承担责任。WeatherBench 2 提供大气归档，Carver 与 Merose 提供 ARCO-ERA5。上述命令从提供方获取原始网格，仓库只记录评分和可复算的处理方法。[WeatherBench 2 数据许可](https://storage.googleapis.com/weatherbench2/datasets/era5/LICENSE) · [ERA5 再分析论文](https://doi.org/10.1002/qj.3803) · [ARCO-ERA5 引用说明](https://github.com/google-research/arco-era5#how-to-cite-this-work)
