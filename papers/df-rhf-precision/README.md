# Can Native FP64 Serve as an Accuracy Benchmark for GPU Quantum Chemistry?

Jianxin Cheng, Independent Researcher

[论文](df-rhf-precision.pdf) · [正文源文件](main.tex) · [文献库](references.bib) · [arXiv 源码包](arxiv-source.tar.gz) · [独立复核包](reproduction.zip)

## 同一个 GPU 结果，换用两个 CPU 参照

图 1(a) 和表 2 固定每个体系的谱白化 GPU 能量，分别与原生 FP64 和补偿谱白化 CPU 能量比较。五组中，后一种差值均更小。噁唑两组采用任一参照均通过，萘两组和四苯乙烯（TPE）只有换成补偿谱白化 CPU 才通过。[配对数据](reproduce/results/benchmark.csv)保留 GPU 记录名、CPU 线程数、各端能量、绝对差和判定。能量差衡量实现间一致性。

图 1(b)、图 2 和表 3 检查单次乘法的精度。所有算法使用相同的双精度输入，参照为尚未舍入到双精度的 binary128 累加值。在 14,093 个非零列上，18 模 Ozaki II 逐列优于两种原生 FP64。12 模的整块误差则在五组中都大于两种原生结果。这里检验的是对称白化乘积。谱白化 SCF 将投影和缩放分开，避免在 Fock 构建中使用重构的对称因子。

表 3 将 $u\chi_F$ 与各组实测值并列。式 (15) 消去图 2(a) 两轴共同的列范数，检验相消能否解释原生 FP64 误差的数量级。五组数据中，CPU 和 GPU 的整块相对误差都落在 $u\chi_F$ 的一半至两倍内。式 (14) 用两端到高精度参照的距离给出相互距离的上下界，逐列判断均与直接测量一致。[分组与汇总结果](reproduce/results/scales.csv)同时列出式 (16) 中对角列对误差平方和的贡献。

表 4 使用另一批 TPE 数据，交叉比较对称与谱白化。即便两端都提高了乘法精度，白化表示不同时仍有约 4.94e−8 Hartree 的能量差。附录 C 的表 5 单列校正、交换复核和投影精度对照。[修订记录](revision-notes.md)区分各轮证据、删减内容与未决问题。

论文要求各端 SCF 残差小于 $10^{-10}$，收敛能量绝对差不超过 $10^{-10}$ Hartree。乘积按式 (13) 的归一化距离判定，阈值为 $10^{-12}$。未收敛步诊断另计。详见[计算入口](../../tools/gpu/research/precision/series.md)与[复核说明](reproduce/README.md)。

## 使用交付文件

两个压缩包可分别解压到空目录。

* **论文源码**包含 `main.tex`、`references.bib`、生成的 `main.bbl`、四份表格宏和两幅矢量图。解压后在根目录连续运行三次 `pdflatex -halt-on-error main.tex` 即可编译。改动引文后需重新运行 BibTeX。
* **独立复核包**包含脱敏的分子坐标、列范数、早期 30 次和五组主测 77 次 RHF 计算的标量记录、对照数据、脚本和结果。参见[复核说明](reproduce/README.md)。不需要 BAGEL、GPU 或网络。原始积分张量和轨道矩阵未打包，无法仅凭此包重算电子结构。

## 从工作区重建

若仅用已保存的表格和图，在本目录使用 Python 3.11.7、TeX Live（含 pdfLaTeX、BibTeX、newtx、natbib）和 Poppler 运行以下命令。

~~~sh
python3 -B build.py --paper-only
~~~

此模式不调用分析和绘图脚本。它编译正文，解包复编源码并比对 PDF 文本，再按已保存的文件清单逐字节核对复核包。它不能检出上游测量或统计结果本身的偏差。

如需从已保存的输入快照重建统计和图表，另装[绘图依赖](reproduce/requirements.txt)，执行本轮使用的完整构建。

~~~sh
python3 -B build.py
~~~

完整构建还会在临时目录中仅从复核包的输入及分析与绘图脚本重建结果，逐字节核对后更新交付文件。中间产物保存在 `build/`。

要从研究记录更新第一批实验的快照，先运行 `python3 -B snapshot.py`，再执行上述构建步骤。该命令会先运行两项数据审计，随后更新 `reproduce/inputs/`。它不会提交计算作业或替换新增的 `series.json` 和 `products/`。上游记录若有变化，请核对正文中引用的数值。

## 研究记录

* [原生 FP64、交换精度与独立收敛](../../tools/gpu/research/rhf_precision.md)
* [固定输入白化、RHF 对照和原始审计](../../tools/gpu/research/precision/README.md)
* [起始能量与固定轨道对照](../../tools/gpu/research/rhf_initial.md)
* [度量重构与谱白化](../../tools/gpu/research/metric_spectral.md)
* [Ozaki II 文献调研](../../tools/gpu/research/precision/ozaki2_literature.md)
* [量子化学数值精度调研](../../tools/gpu/research/precision/quantum_chemistry_precision.md)
