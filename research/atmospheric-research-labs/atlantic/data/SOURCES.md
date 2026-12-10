# 数据来源与时间轴

- `hgt_djf.nc` 来自 [eofs 官方仓库的样例数据目录](https://github.com/ajdawson/eofs/tree/master/lib/eofs/examples/example_data)。使用的原始 Git blob SHA-1 为 `70b98d84d0c87967a6ca83b2c174847b85b2e83a`，文件 SHA-256 为 `2023b8194390343ebeb7d534a6e675ba56e9c8f013cc07a3fb0abadce48efee2`，743,444 字节。上游仓库的许可文本随附为 `COPYING-upstream.txt`。上游教程说明数据为冬季平均 500 hPa 位势高度；数据文件只记录 CF-1.0 等有限元数据，此处不指定未核实的上游再分析产品、版本或生产日期。
- 文件含 65 个 12 月至次年 2 月的季节平均、1 个气压层、29 个纬度和 49 个经度。按每一冬季结束年份标记为 1948–2012。代码对 `bounds_time` 按 CF 混合 Gregorian 历解码，每段从 12 月 1 日至次年 3 月 1 日（右端开区间）。不将其误读成年度平均，也不依靠文件名推断年份。
- `cpc_nao_1949_2012.csv` 的数值行来自 [NOAA PSL 发布的 CPC 月度指数](https://psl.noaa.gov/data/correlation/nao.data)，按原表 12 个月顺序保存，仅重排为 CSV，保留缺失码 -99.90。收录 1949–2012 以匹配高度场用途。对于冬季 y，取 y−1 年 12 月、y 年 1 月和 2 月的等权平均，任一缺失即设缺失。它只在检验环节使用，不参与选址、拟合或主成分定向。
- 查阅日期为 2026-12-10。[NOAA CPC 对 NAO 的说明](https://www.cpc.ncep.noaa.gov/data/teledoc/nao.shtml)与[NCAR 对海平面气压 PC 型 NAO 的定义说明](https://climatedataguide.ucar.edu/climate-data/hurrell-north-atlantic-oscillation-nao-index-pc-based)有助区分同一个环流现象的不同统计定义。
