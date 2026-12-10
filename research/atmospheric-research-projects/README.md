# 从 learning-gcm 出发的大气研究实验

> GitHub 公开版的部分观测原始输入从上游按需恢复。[恢复方法与验证入口](../README.md#在本机打开与复现) · [来源与归属](../THIRD_PARTY.md)。

这套材料连接理想动力核心、天气回报和真实气候记录。解压后先打开 [START.html](START.html)，按研究方向和可用时间选择。可以直接看图、打开笔记本，或在 WSL / Windows 的 Python 环境中复算。每个目录由一个科研问题组织，并保留比较对象、原始来源、代码、结果与局限。

## 从哪里开始

| 研究问题 | 推荐入口 | 可以亲自复算的关键结果 |
|---|---|---|
| 大尺度急流中的扰动怎样增长？ | [GCM 斜压波图文报告](gcm/report.html) · [程序与推导](gcm/README.md) | 同一弱波在切线方程和非线性原方程中的增长；空白、步长与初始振幅对照 |
| 为什么最快增长的波随分辨率改变？ | [固定耗散尺度的补充报告](gcm/transfer/report.html) · [动能收支与静止试验](gcm/review/README.md) | 固定一个物理耗散尺度后扫水平、垂直分辨率，并检验谱尾能量 |
| GCM 能否找到 2020 年美莎克的中心？ | [离线逐时地图](maysak/maysak-map.html) · [动手笔记本](maysak/maysak_lab.ipynb) · [完整方法](maysak/README.md) | 格点涡度峰、气压低点和环境风引导的轨迹对同一事件给出不同答案 |
| 换一家台风机构作参照，距离会变多少？ | [多机构中心评估](scale/README.md) | 筛除插值，逐时比较五家机构的记录，并用冻结的模式格点中心重新评分 |
| 历史统计回报与当年业务预报差多远？ | [配对程序与入门](forecast/README.md) · [跨年结果](forecast/multiyear) | 2020 和 2021 年逐次核对；2019、2022 年聚合资料另给可辨识范围 |
| 画一个覆盖三分之二的台风路径误差圈容易吗？ | [教程](cones/README.md) · [已执行的笔记本](cones/tutorial.ipynb) | 按历史风暴校准，按未来年份验证。分别计算单时效与四个时效同时覆盖的概率 |
| 南京的夏季暖夜是否比高温日增多得更快？ | [南京站研究](nanjing/README.md) · [日值笔记本](nanjing/nanjing_heat.ipynb) | 结合旧址、迁站、夏季完整度、合肥对照和不确定区间解释趋势 |
| 知道前一冬天的海温，有助于预测南京、合肥接下来的夏天吗？ | [逐年回报](teleconnection/README.md) · [离线交互](teleconnection/explorer.html) | 切换地点、阈值和基线，观察留出年份的真实得失，检验有无增量预测力 |
| 热带对流为何看起来在东传？能由此估出波速吗？ | [热带波谱教程](waves/README.md) · [笔记本](waves/tropical_waves.ipynb) · [理论色散线检验](waves/dispersion) | 对五年真实 OLR 做波数—频率谱，区分“有东传信号”和“学出了独特波速” |

另有三项直接检验上述结论的延伸。[美莎克的气压投影实验](maysak/projection/README.md)把时间固定在起点，分离谱投影与地形折算顺序的影响；[理想低压采样实验](scale/sampling/README.md)将检出率与定位精度分开；[南京暖夜的两周提前预测](subseasonal/README.md)把 MJO 指数与当天已能知道的当地温度信息作公平对照。

先看[八页实验手记](guide/research-guide.pdf)，再决定选哪一条深入。若要和导师讨论，可用[五分钟汇报提纲](guide/mentor-brief.md)。各数据产品均保留来源说明；其中再分析、历史最佳路径和回顾性指数包含事后处理，不能表述为实时业务重放。

## 进一步的独立项目

| 想做的事情 | 项目入口 | 关键对照 |
|---|---|---|
| 用大学在线课从头搭一个热带环流模型 | [Gill 热带加热响应](gill/README.md) · [27 种设定的离线交互](gill/outputs/gill_explorer.html) | 解析解、物理网格与时间积分；关掉热源后查看东西传播 |
| 用奇异值分解找 12 小时内放大最快的扰动 | [最优初值实验](optimal/report.html) | 与特征模态、风温压权重敏感性、守恒的一层解析对照和真实非线性积分交叉检验 |
| 从南京的一次探空计算对流能量 | [CAPE/CIN 教程](sounding/README.md) · [已执行笔记本](sounding/nanjing_parcel.ipynb) | 地面和混合层气块，缺露点时的截断，独立探空的 MetPy 公开基准 |
| 预测 50 hPa 平流层风 | [QBO 观测研究](qbo/README.md) · [离线时间—高度剖面](qbo/explorer.html) | 用 50 年的七层风检验相位下传，再与两种合理的留出预报基线比较 |
| 检查皮纳图博火山喷发后的上下层温度 | [火山事件研究](volcano/README.md) · [已执行笔记本](volcano/tutorial.ipynb) | NASA 气溶胶、地表与卫星分层温度、同期 ENSO、低气溶胶对照年份 |

美莎克还附[九组真实压力干预](maysak/perturbation/README.md)、[压力和环流的四组受控实验](maysak/balanced/report.html)与[跨两个另外天气过程的投影检查](maysak/projection/holdout/README.md)。Gill 的[合成观测反演](gill/inverse/README.md)检验由几个站点能否识别热源特征。QBO 的[两次中断压力测试](qbo/disruptions/README.md)展示正常时期的技巧何时会失效。另附[动力学审计](audit/dynamics/README.md)、[观测方法复核](audit/observations/README.md)，以及一份可以自己写代码、自己验收的[探空盲测挑战](challenge/README.md)。

样本量也是研究设计的一部分。[高温日预测的检验功效](power/README.md)用南京 28 个留出夏季的配对误差，估算未来 20、30 或 50 年的新资料在什么条件下能检验微小改善。它把假设效应和已经证实的效应分开。[台风 48 小时概率预报](energy48/README.md)则用 289 场留出风暴检验二维方向信息的增量。[笔记本复算说明](audit/notebooks/README.md)记录了在独立目录中实际重新执行了哪些单元，包括可用普通 Python 复算的 [Gill 离线笔记本](gill/gill_lab_offline.ipynb)。

## 环境与验证

基础分析需要 Python 和 NumPy。建议使用 Python 3.11 或更高版本。可用 `python -m venv .venv` 建立环境，安装 NumPy 后运行 `python check_all.py`。部分原始数据下载、重新解码全球输入及 Jupyter 界面另有依赖，详见各目录说明。打包的派生数组已足够在离线环境做主要诊断和验证。GCM 重新积分需要固定版本的上游模式，包内提供提交号和核对命令。

```bash
python -m pip install numpy
python check_all.py
cd maysak
python track.py
python steering.py
```

如已取得指定的原模式提交，运行 `python check_all.py --upstream /path/to/learning-gcm` 可额外验证真实动力核心。自测挑战有意保留待修改的 starter，因此请按挑战说明单独运行公开测试；初次出现失败正是这份练习的起点。研究目录的 `../PUBLIC-MANIFEST.sha256` 记录公开文件校验值。建议复制一个实验目录后再改参数，并保留原版作对照。
