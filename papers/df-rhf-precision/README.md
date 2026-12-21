# Can Native FP64 Serve as an Accuracy Benchmark for GPU Quantum Chemistry?

Jianxin Cheng, Independent Researcher

[论文](df-rhf-precision.pdf) · [正文源文件](main.tex) · [文献库](references.bib) · [arXiv 源码包](arxiv-source.tar.gz) · [独立复核包](reproduction.zip)

2026-12-21 的[修订记录](revision-notes.md)列出本轮修改、依据、未采用的建议和待补工作。正文、图表和复核包沿用原有实验记录。

## 证据与范围

图 1a 固定 TPE 的 18 模 Ozaki II 白化乘积。取相同的容差参数 $t=10^{-12}$，与舍入到 binary64 的 binary128 点积比较，96 列全部通过。换用原生 CPU 或 GPU FP64，各有 45 列超限。逐列阈值还取决于输出范数。保存的范数和式 (13) 的距离上下界足以判定这些列。表 2 的两个 45 则来自两种原生结果各自与舍入参照的比较。样本有意纳入了 32 个对角列，不能据此估计全部 AO 对的超限比例。

图 1b 固定 GPU 收敛结果，更换 CPU 比较对象。图 4 区分度量重构、谱白化和保留空间残差。表 4 按固定条件汇总收敛能量差，[逐行数据来源](reproduce/README.md#table-4-source-records)随复核包提供。仅固定输入的白化乘积有独立的 binary128 累加参照。完整 SCF 能量差衡量实现间的一致性。TPE 覆盖白化和完整 RHF，噁唑仅覆盖白化乘积。计时限于原记录中的单卡配置。

本文沿用研究记录中的收敛能量比较门限 $10^{-10}$ Hartree。它与 SCF 残差停止条件分别判定，也独立于[项目现行验收规范](../../docs/gpu/VALIDATION.md)。

## 使用交付文件

两个压缩包可分别解压到空目录。

* **论文源码**包含 `main.tex`、`references.bib`、生成的 `main.bbl`、两份表格宏和五幅矢量图。解压后在根目录连续运行三次 `pdflatex -halt-on-error main.tex` 即可编译。改动引文后需重新运行 BibTeX。
* **独立复核包**包含脱敏的分子坐标、列范数、30 次 RHF 计算的标量记录、对照数据、脚本和结果。参见[复核说明](reproduce/README.md)。不需要 BAGEL、GPU 或网络。原始积分张量和轨道矩阵未打包，无法仅凭此包重算电子结构。

## 从工作区重建

本轮只用已保存的表格和图。在本目录使用 Python 3.11.7、TeX Live（含 pdfLaTeX、BibTeX、newtx、natbib）和 Poppler 运行以下命令。

~~~sh
python3 -B build.py --paper-only
~~~

此模式不调用分析和绘图脚本。它编译正文，解包复编源码并比对 PDF 文本，再按已保存的文件清单逐字节核对复核包。它不能检出上游测量或统计结果本身的偏差。

如需从已保存的输入快照重建统计和图表，另装[绘图依赖](reproduce/requirements.txt)，执行完整构建。

~~~sh
python3 -B build.py
~~~

完整构建还会在临时目录中仅从复核包的输入和两个分析脚本重建结果，逐字节核对后更新交付文件。中间产物保存在 `build/`。

要从项目记录更新快照，先运行 `python3 -B snapshot.py`，再执行上述构建步骤。该命令会先运行两项数据审计，随后更新 `reproduce/inputs/`。它不会提交计算作业。上游记录若有变化，请核对正文中引用的数值。

## 项目记录

* [原生 FP64、交换精度与独立收敛](../../tools/gpu/research/rhf_precision.md)
* [固定输入白化、RHF 对照和原始审计](../../tools/gpu/research/precision/README.md)
* [起始能量与固定轨道对照](../../tools/gpu/research/rhf_initial.md)
* [度量重构与谱白化](../../tools/gpu/research/metric_spectral.md)
* [Ozaki II 文献调研](../../tools/gpu/research/precision/ozaki2_literature.md)
* [量子化学数值精度调研](../../tools/gpu/research/precision/quantum_chemistry_precision.md)
