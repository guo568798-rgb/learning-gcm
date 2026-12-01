# 2 米空气温度验证

教程 6.6 发布了 2 米气温评分，风场一项采用 850 hPa 矢量风。本项目在三次十天预报的直接起报和 12 小时松弛起报上诊断 2 米气温。两种起报使用同一资料、T21/L8 网格和 1200 秒步长。每个验证时刻同时保留直接、松弛和持续性三种 RMSE。[教程 6.6 评分表](https://sunmoumou1.github.io/PlaSiC/tutorial/6-experiments/6.6-era5-initialized-10day-forecasts/)

## 怎样从模式层得到 2 米气温

计算高度从模式地面向上量起。用 $T_s$ 表示当前陆地或海洋的皮温，$T_1$ 和 $\sigma_1$ 表示最低完整大气层的气温和坐标。与动力核一致，把此层视为干静力、层内温度常数，并以当地地面气压 $p_s$ 作为位温参考气压。这样地表位温为 $T_s$，最低层有

$$
z_1=-\frac{R_dT_1}{g}\ln\sigma_1,\qquad
\theta_1=T_1\sigma_1^{-R_d/c_p},\qquad
\frac{p(z)}{p_s}=\exp\!\left(-\frac{gz}{R_dT_1}\right).
$$

在两个端点之间使用中性对数位温廓线。$\ln(1+z/z_{0h})$ 在地面取零，可将皮温作为下端边界。诊断高度 $z=2$ m 时

$$
w=\frac{\ln(1+z/z_{0h})}{\ln(1+z_1/z_{0h})},\qquad
T(z)=[T_s+w(\theta_1-T_s)]\left[\frac{p(z)}{p_s}\right]^{R_d/c_p}.
$$

$z_{0h}$ 为本项目的热力粗糙度假设。陆地取 0.01 m，开阔水面取 0.0001 m，完全覆冰取 0.001 m。部分海冰使用表面方案的有效覆盖率 $f_i=\min(M_i/200,1)$，在对数粗糙度上按 $f_i$ 插值。这里给出屏幕高度的教学近似，未引入稳定度修正、植被位移高度或逐格观测粗糙度。T21/L8 的 $\sigma_1=0.9375$，$T_1=280$ K 时对应约 529 m。这样的分层分辨不了夜间浅逆温，尤其要谨慎解释陆地个例。诊断每次从预报当时的皮温和最低层气温计算，ERA5 的未来气温仅进入评分。[实现](../learning_gcm/near_surface.py) · [教程的近地面温度和交换系数讨论](https://sunmoumou1.github.io/PlaSiC/tutorial/3-parameterizations/3.2-surface-fluxes/)

## 验证资料与命令

逐日读取 WeatherBench 2 全球 64×32 ERA5 归档的 `2m_temperature`（K）。核对原生时间、维度、单位和经纬度，以及起报场与原初始化文件逐点一致。用球面重叠面积映射到高斯网格。持续性预报一直使用起报时的 2 米气温分析。每个时效取两组预报、当天分析和起报分析的共同有限格点，再用同一高斯面积权重计算三项 RMSE。起报时的实况是陆面初值的输入，模式仍须通过独立的垂直诊断得到 2 米气温。[WeatherBench 2 数据说明](https://weatherbench2.readthedocs.io/en/latest/data-guide.html) · [数据与积分入口](../tools/forecast_near_surface.py)

按实验数据说明备好 ERA5 直接和松弛输入后，可以单独复算此项。第一次运行会补取缺少的公开数据块，并在记录中保存原始数据块和输入文件的 SHA-256。

~~~powershell
uv run --locked --extra inputs python tools/forecast_near_surface.py --data runs/inputs --out runs/verification
python -m unittest discover -s tests -p test_near_surface.py -v
~~~

## 三次预报的结果

每例在起报时和第 1 至第 10 天各验证一次。33 个时刻均有全部 2,048 个格点参与评分。

| 起报日（UTC） | 第十天直接起报 RMSE | 第十天松弛起报 RMSE | 第十天持续性 RMSE |
| --- | ---: | ---: | ---: |
| 2020-01-15 | 6.80 K | 6.66 K | 3.44 K |
| 2020-07-15 | 5.25 K | 5.18 K | 2.43 K |
| 2020-09-01 | 6.17 K | 6.21 K | 3.23 K |

在第十天，三个个例的持续性预报误差均低于两种模式预报。12 小时松弛在冬、夏个例略微降低误差，在九月个例略微增大误差。零时效直接起报的误差为 2.48–3.07 K，包含最低层、皮温与验证高度之间的代表性差异。三个个例和这个网格分辨率所给出的误差不能代表全年平均预报技巧。[冬季逐日记录](experiments/near-surface-winter2020.json) · [夏季逐日记录](experiments/near-surface-summer2020.json) · [九月逐日记录](experiments/near-surface-typhoon2020.json)
