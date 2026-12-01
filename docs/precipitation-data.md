# 24 小时累计降水与 SEEPS 气候态

三个起报日各有 41 个时效，从 0 到 240 小时每隔 6 小时取一次。使用 WeatherBench 2 已计算的 ERA5 `total_precipitation_24hr`。该数值表示截至有效时刻 $t$ 的前 24 小时总量 $(t-24\,\mathrm{h},t]$，归档单位为米，乘以 1000 后以毫米保存。持续性预报始终使用截止起报时刻的实况累计量。模式积分满 24 小时后才有完全落在自由预报期内的可比窗口。[ERA5 降水归档的元数据](https://storage.googleapis.com/weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr/.zmetadata) · [PlaSiC 教程数据来源](https://github.com/sunmoumou1/PlaSiC/blob/6f37122ee3039939483eca08f72f070d206efac2/experiments/forecast_era5/scripts/fetch_wb2_truth.py)

## 干日概率与强降水阈值

WeatherBench 2 用 1990–2019 年 ERA5 预先建立了逐格点、逐历日、逐时次气候态。24 小时雨量低于 0.25 mm 判为干日，湿日雨量的 $2/3$ 分位数是区分轻降水和强降水的阈值。读取存档中的两项统计量即可复算这次评分。[气候态元数据](https://storage.googleapis.com/weatherbench2/datasets/era5-hourly-climatology/1990-2019_6h_240x121_equiangular_with_poles_conservative.zarr/.zmetadata) · [WeatherBench 2 的分位数定义](https://github.com/google-research/weatherbench2/blob/main/scripts/compute_climatology.py)

- **干日概率 $p_1$。** 在每个源格点，对已发布的 `total_precipitation_24hr_seeps_dry_fraction` 的 366 个年内日序和 00、06、12、18 UTC 四个时次等权平均，缺值不参与分子或分母。读取最后一个存储块时剔除超出第 366 天的填充值。该变量沿用了降水的单位属性，但数值本身是无量纲比例，程序核对其在 $[0,1]$ 内。
- **湿日强降水阈值。** 对每个预报有效时刻，用当年的实际日序和 UTC 小时选择 `total_precipitation_24hr_seeps_threshold`。2020 年是闰年，7 月 15 日为第 197 天，9 月 1 日为第 245 天。每个时效使用各自的阈值，按米转为毫米。SEEPS 只在阈值有限且 $0.1<p_1<0.85$ 的区域计分。[WeatherBench 2 评分实现](https://github.com/google-research/weatherbench2/blob/main/weatherbench2/metrics.py)

两份归档使用 240 个经度和 121 个纬度，间距 1.5°，纬度格点包含两极。源单元以相邻格点的中点为边界，极区最外单元从 89.25° 延伸至 90°。目标为 T21 的 32×64 高斯网格，在经度和 $\mu=\sin\phi$ 上按单元交叠面积加权。这样完整降水场的全球面积平均在映射前后相同。阈值有缺值的目标单元仅使用有效交叠面积，整格缺失则保留空值。$p_1$ 和湿阈值均在源格点先计算气候统计，再映射到目标网格。这种阈值近似与先将三十年的每次降水映射到 T21 后再取分位数的数值可能不同。上游教程采用双线性插值，重映射方法及分辨率均会影响分数。

## 实际输入检查

每例逐一核对 41 个有效时刻，共 123 张雨量场。源雨量均为有限值，部分格点有不足 0.0001 mm 的负值。准备程序把 $[-0.001,0)$ mm 的微小负雨量归零，遇到更大的负值或缺失的实况雨量会报错。格点数按空间和时次累计。归零后的全球面积平均映射误差最多为 $8.9\times10^{-16}$ mm。

| 起报日（UTC） | 源雨量最小值（mm） | 归零格点数 | 源湿阈值缺测格点数 | 起报前 24 h 全球平均雨量（mm） |
| --- | ---: | ---: | ---: | ---: |
| 2020-01-15 | −0.00004470 | 57,050 | 906 | 2.8672 |
| 2020-07-15 | −0.00008568 | 54,479 | 3,199 | 3.0455 |
| 2020-09-01 | −0.00008568 | 33,175 | 881 | 3.2706 |

每例包含 1,190,640 个源格点时次。映射后，这些个例的所有目标格点均有可用湿阈值，范围为 0.334–19.268 mm。按干日概率筛选，实际有 1,673 个高斯格点进入评分，覆盖全球面积的 81.2603%。首次下载的压缩源文件合计约 187 MB。[模型降水诊断与评分](precipitation.md)

## Windows 复算

在仓库根目录运行以下命令。从公共 HTTPS 存储读取所选时段的降水及既有气候统计，缓存于指定目录。再次运行可复用已下载的存储块。

```powershell
uv run --with numcodecs==0.16.6 python tools/prepare_precipitation.py --out runs/inputs
```

可追加 `--case winter2020` 单独准备冬季个例。每个 `<case>-precip.npz` 均带有网格坐标、起报时刻、有效时刻和预报时效。降水与湿阈值的数组形状为 $(41,32,64)$，干日概率为 $(32,64)$。`<case>-precip-sources.json` 记录来源目录和各存储块 SHA-256，可复查解码前的原始字节。生成的输入留在运行目录。[数据使用条款](https://storage.googleapis.com/weatherbench2/datasets/era5/LICENSE) · [WeatherBench 2 数据说明](https://weatherbench2.readthedocs.io/en/latest/data-guide.html)
