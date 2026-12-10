# 大气科学研究实作

这套中文材料从理想化数值模式走到天气预报和真实观测。想延续原 GCM，可以先做斜压波实验。想从一次真实观测开始，可以用南京探空独立算一遍浮力。

| 项目 | 从哪里进入 | 可以检验的问题 |
|---|---|---|
| Lorenz-96 观测网与资料同化 | [实验说明](lorenz96-lab/README.md) · [讲义 PDF](lorenz96-lab/field-notes.pdf) | 观测布局与模式误差如何改变集合分析的结果？ |
| 五个大气科研实验 | [项目索引](atmospheric-research-labs/README.md) · [中文导读](atmospheric-research-labs/guide/atmosphere-research-guide.pdf) | 比较斜压急流、台风统计回报、ENSO、海冰反馈和北大西洋环流的不同研究方法。 |
| GCM、观测与预报的综合研究 | [完整索引](atmospheric-research-projects/README.md) · [八页导读](atmospheric-research-projects/guide/research-guide.pdf) | 用同一套动力核心做扰动增长、美莎克初始化和预报实验，再用台站、探空及卫星资料检验物理解释。 |

**直接动手**　[南京探空盲测](atmospheric-research-projects/challenge/README.md)可以只用 Python 标准库完成。[Gill 模型](atmospheric-research-projects/gill/README.md)配有可调热源的离线交互页。[数值证据索引](research-results-index.csv)给出 28 个结果对应的字段、选行条件和源文件散列，表内路径以 `atmospheric-research-projects/` 为起点。

## 在本机打开与复现

克隆仓库或下载并解压仓库 ZIP，双击 `research/atmospheric-research-projects/START.html`，即可浏览 23 个实作与复核入口。GitHub 上的 Markdown 与 PDF 可直接阅读。离线 HTML 的交互功能需在浏览器中打开本地文件。

在仓库根目录运行下面的命令可检验公开文件的字节完整性，并查看哪些外部输入仍待恢复。

```sh
python research/verify_public.py
```

若需重跑全部观测测试，在装有 NumPy 的环境中执行以下命令。它按来源恢复 14 个外部输入，文件内容与原研究快照的核对方式见[来源与归属](THIRD_PARTY.md)。

```sh
python research/restore_external_inputs.py --root research/atmospheric-research-projects
python research/atmospheric-research-projects/check_all.py --upstream .
```

数据源变动或无法联网时，可用 `--cached DIRECTORY` 指向已取得的上游原始文件。三个项目目录各有自己的运行说明。随研究附带的个例诊断和样本外回报用于教学与方法检验，不能作为实时业务预报。
