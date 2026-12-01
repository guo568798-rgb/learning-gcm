# 第五章 · 模式时间和太阳入射

## 5.1 同一个时钟驱动强迫和存档

模式从指定日期的 00:00 UTC 或指定时分秒出发，第 $n$ 步结束在 $t_n=n\Delta t$，辐射取步中点。公历按四年、百年和四百年规则处理闰日，另可选每月 30 天的 360 日历。后者能表示 2 月 30 日。存档记录历法、起点、步长和步数，换一台电脑可以还原模式时间。历史 CO₂ 按步中点的年份读取。

## 5.2 纬度、季节与昼夜

设 $M$ 为从近日点开始的平近点角，偏近点角 $E$ 满足 $E-e\sin E=M$。用牛顿法求解后，日地距离比 $r/a=1-e\cos E$，真近点角由 $\operatorname{atan2}(\sqrt{1-e^2}\sin E,\cos E-e)$ 给出。真近点角加上近日点处的太阳黄经得到 $\lambda$，太阳赤纬满足 $\sin\delta=\sin\varepsilon\sin\lambda$。本项目采用固定现代近似轨道，$e=0.0167$、黄赤交角 $\varepsilon=23.439^\circ$、近日点约在 1 月 3 日。教程的上游版本另外选用了固定的公元 1 年轨道参数。[上游轨道说明](https://sunmoumou1.github.io/PlaSiC/tutorial/5-time-control/5.2-solar-orbital-geometry/)

纬度 $\phi$、地方太阳时角 $h$ 对应的大气顶入射短波为

$$Q=S_0(a/r)^2\max(0,\sin\phi\sin\delta+\cos\phi\cos\delta\cos h).$$

日平均模式用日落时角 $H=\arccos[\mathrm{clip}(-\tan\phi\tan\delta,-1,1)]$，计算

$$\overline Q=\frac{S_0}{\pi}(a/r)^2[H\sin\phi\sin\delta+\cos\phi\cos\delta\sin H].$$

例如 2000-06-21 12:00 UTC，本实现得到赤纬 23.435°，距离比 1.016329，T21 网格日平均入射为 329.418 W/m²，几何值 $S_0(a/r)^2/4$ 为 329.404 W/m²。剩余差异来自水平积分。验证还覆盖极夜零入射、极昼、日期跨年和世纪闰年。[实现](../learning_gcm/solar.py) · [可重复测试](../tests/test_solar.py)
