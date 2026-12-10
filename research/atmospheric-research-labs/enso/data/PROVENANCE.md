# 两条月度指数的来源与复查

快照取得于 2026 年 12 月 10 日。两个 `.data` 是从 NOAA 公开纯文本逐行保留的快照，完整保留数值行与文件末尾说明。网页读取层可能规范化空格、换行，以下散列标识随包文件，不代表 NOAA HTTP 响应的原始字节。没有插值或季节平均。数据站没有在这些文件中给出精确更新时间。

| 数据 | 原始来源与定义 | 本包有效月份 |
|---|---|---|
| Niño-3.4 | [NOAA PSL 发布的月度文本](https://psl.noaa.gov/data/correlation/nina34.anom.data)。以该文件末尾标识为准，使用 ERSST v6 的海温距平，范围 5°S–5°N、170°W–120°W，基准期 1981–2010，单位 °C。该月度值与三个月滑动平均 ONI 不同。 | 1948-01 至 2026-11，947 个月 |
| SOI | [NOAA PSL 发布的 CPC 月度文本](https://psl.noaa.gov/data/correlation/soi.data)。与 [CPC 原表](https://www.cpc.ncep.noaa.gov/data/indices/soi)的第一段 ANOMALY 相符，为标准化后的塔希提海平面气压减去标准化后的达尔文气压，指数单位。第二段 STANDARDIZED DATA 还除以该差值的标准差，数值尺度不同，不能混用。例如 1951-01 两段分别为 2.5 和 1.5。[CPC 算法与基准期说明](https://www.cpc.ncep.noaa.gov/data/indices/Readme.index.shtml)列出 1981–2010 的距平参考期。 | 1951-01 至 2026-11，911 个月 |

两套数据末尾均以 -99.99 表示缺失。1948–1950 的 SOI 全缺失。截至快照日期，两者的 2026 年 12 月槽均为缺测。两项皆有效的连续区间内没有缺月，共 911 对。为避免相似页面混淆，产品版本和范围依据本包实际数据文件。PSL 也发布 HadISST、其他版本的 ERSST 和来自其他机构的 SOI。

`indices.csv` 由两个随包源表按月份外连接得到，末尾两项皆缺失的月份已剔除，单项缺失写为空白。没有再做基准期变换。运行 `python data/rebuild_indices.py` 会比较源表校验和，再解析并逐字节核对本包 CSV，不会覆盖数据。

| 文件 | SHA-256 |
|---|---|
| nino34.data | ee8d1aaa881d24b79a1c2c43d34acc4e733e0ee2bb90a10f384ae98f7dd825ac |
| soi.data | 9d883d3798bf8df7488b88570d75b2f229e25d94a075dedd2c25c73f50821736 |
| indices.csv | bbe1dddb3b7ed98878626e308bcd097de1a2912bdce9dc1d21c5161dce4adde2 |

本包使用一次性取得的研究级修订序列。早年实际发布时的数据、产品版本或月度发布时间可能不同。[CPC 更新说明](https://www.cpc.ncep.noaa.gov/data/indices/Readme.index.shtml)称当月指数通常在次月 10 日前后更新。回算实验应说明可利用哪一个观测月份，不能把归属某月的完整指数假定为该月第一天即可使用。
