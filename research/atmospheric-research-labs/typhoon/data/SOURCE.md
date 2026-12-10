# 西北太平洋最佳路径资料

日本气象厅（JMA）RSMC Tokyo 提供[官方历史路径压缩包、更新记录和年份索引](https://www.jma.go.jp/jma/jma-eng/jma-center/rsmc-hp-pub-eg/besttrack.html)。字段、时刻、编号和分类按 [JMA 的定宽格式说明](https://www.jma.go.jp/jma/jma-eng/jma-center/rsmc-hp-pub-eg/Besttracks/e_format_bst.html)解释。

为便于重现，本包保存的是 [Krys1215 镜像中的 bst_all.txt](https://github.com/Krys1215/RSMC-Tokyo---Typhoon-Center-Best-Track-Data/blob/main/bst_all.txt) 的一份历史快照。下载并验证于 2026-12-10。其内容覆盖 1951 年至 2023 年第 3 个编号系统；2023 年不完整，统计截至完整的 2022 年。此快照不包含 JMA 后来的全部订正，不能把它说成最新的官方产品。

- 完整 Git blob SHA-1 为 `4f9875f41762497c135235bace6e96e90f9a6e70`。
- SHA-256 为 `536c7dbe0b3a253987ca43f3cc6809d87365d9726158868cccc7efe00b6f4405`，大小为 5,791,988 字节，70,634 条 80 字符记录，以 CRLF 分行。已逐字节验证。
- 抽查个例时，美莎克（2020 年第 9 号）在 9 月 1 日 00 UTC 的记录给出 26.9°N、126.0°E、935 hPa、95 kt。气压、风速和时刻与 [JMA 2020 年年报第 103 页（印刷页码）](https://www.jma.go.jp/jma/jma-eng/jma-center/rsmc-hp-pub-eg/AnnualReport/2020/Text/Text2020.pdf#page=108) 相符。这项抽查不能证明所有历史记录与最新产品都一致。

资料是风暴过后整理的最佳路径，不能当作当时在业务系统中实时收到的定位数据。本项目评估路径位置误差，文中没有用气压或风速误差代替路径误差。请在复用数据时保留 JMA 来源信息。
