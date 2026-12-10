# JMA 2021 年报逐时预报误差

数字来自 RSMC Tokyo–Typhoon Center [2021 年报附录 3](https://www.jma.go.jp/jma/jma-eng/jma-center/rsmc-hp-pub-eg/AnnualReport/2021/Text/Text2021.pdf#page=63)。这批数据覆盖全部 22 场命名热带气旋，含 7 张续页。PDF 从封面数起第 63–91 页对应印刷页码 59–87。对于续页，未重复月份时按同场上一页延续。

宽表保存 543 个起报时刻的 UTC 日期、最佳与临时等级和 6 个位置误差格。长表保存 1,969 个非空值，其中 531 个为 0 小时中心定位差，1,438 个为 24–120 小时预报，二者不可混算。空格表示没有该时效的核验数值。位置误差单位为 km。部分电子表格未为整页无 120 小时误差的时效留出完整的空列；录入时按分组统计校正列界，避免把下一个气压误差列串入。

第 4.1 表的五个时效使用其正文正式检验口径。全年 24、48、72、96、120 小时分别有 391、303、227、162、111 例，平均误差 87、157、225、261、264 km。Dianmu 全年表内没有这五个时效的正式样本；其附录仍保留 TD 的数值。两种检验集合不能直接相加。

在此目录运行 `python check_2021.py`。程序核对长宽格式、不重复起报和时序，重算附录 264 个分组样本数及 199 个非空均值，重算第 4.1 表 115 个样本数及 86 个非空均值。所有样本数一致，两组均值与取整后逐例数据重算值的最大绝对差均为 0.833 km。校验源包括 [Surigae 首页](https://www.jma.go.jp/jma/jma-eng/jma-center/rsmc-hp-pub-eg/AnnualReport/2021/Text/Text2021.pdf#page=64)、[续页](https://www.jma.go.jp/jma/jma-eng/jma-center/rsmc-hp-pub-eg/AnnualReport/2021/Text/Text2021.pdf#page=65) 和 [Rai 末页](https://www.jma.go.jp/jma/jma-eng/jma-center/rsmc-hp-pub-eg/AnnualReport/2021/Text/Text2021.pdf#page=91)。资料来自官方 PDF 的可检索表格文本，未对全部页面图像人工逐格复查。
