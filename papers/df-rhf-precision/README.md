# Can Native FP64 Serve as an Accuracy Benchmark for GPU Quantum Chemistry?

Jianxin Cheng, Independent Researcher

[论文](df-rhf-precision.pdf) · [正文源文件](main.tex) · [文献库](references.bib) · [arXiv 源码包](arxiv-source.tar.gz) · [独立复核包](reproduction.zip)

## 同一个 GPU 结果，换用两个 CPU 参照

图 1(a) 和表 2 固定每个体系的谱白化 GPU 能量，分别与原生 FP64 和补偿谱白化 CPU 能量比较。五组中，后一种差值均更小。噁唑两组采用任一参照均通过，萘两组和四苯乙烯（TPE）只有换成补偿谱白化 CPU 才通过。[配对数据](reproduce/results/benchmark.csv)保留 GPU 记录名、CPU 线程数、各端能量、绝对差和判定。能量差衡量实现间一致性。

图 1(b)、图 2 和表 3 检查单次乘法的精度。所有算法使用相同的双精度输入，参照为尚未舍入到双精度的 binary128 累加值。对称白化乘积的 14,093 个非零列中，12 模 Ozaki II 每列误差均大于两种原生 FP64 的误差，14 模有 6,882 列优于两者，16、18、20 模均逐列优于两者。[扫描结果](reproduce/results/modulus_scan.csv)区分了逐列排序、门限判定和整块误差。谱白化 SCF 将投影和缩放分开，避免在 Fock 构建中使用重构的对称因子。

第 2.2 节将原生乘积的相对误差写成相消比与各点积后向误差加权均方根的乘积。式 (15) 消去图 2(a) 两轴共同的列范数。表 3 中两种原生 FP64 的整块误差为 $u\chi_F$ 的 0.780 至 1.834 倍。这是五组实测范围，经典最坏界为 $qu\chi_F$。式 (14) 用两端到高精度参照的距离给出相互距离的上下界，逐列判断均与直接测量一致。[分组与汇总结果](reproduce/results/scales.csv)同时列出式 (16) 中对角列对误差平方和的贡献。

附录 A 将实际采用的快速缩放和整数重构与 [Uchino、Ozaki 和 Imamura 的定理 2](https://arxiv.org/html/2602.02549v1#S4)区分开来。两者的截断项都含模积的平方根倒数，但操作数因子和重构方式不同。论文根据[改进快速缩放公式](https://arxiv.org/html/2606.29129v2#S4)推导理想条件下的界。原记录未保存实际行列缩放指数，因而无法逐项验证该界或由它确定通用模数。

表 4 使用另一批 TPE 数据，交叉比较对称与谱白化。即便两端都提高了乘法精度，白化表示不同时仍有约 4.94e−8 Hartree 的能量差。第 2.3 节推导了固定密度下库仑和交换两项的能量响应，说明为何仅凭抽样列的相消比无法预言重构替换的能量变化。附录 C 的表 5 单列校正、交换复核和投影精度对照。[修订记录](revision-notes.md)区分各轮证据、删减内容与未决问题。

论文要求各端 SCF 残差小于 $10^{-10}$，收敛能量绝对差不超过 $10^{-10}$ Hartree。乘积按式 (13) 的归一化距离判定，阈值为 $10^{-12}$。未收敛步诊断另计。详见[计算入口](../../tools/gpu/research/precision/series.md)与[复核说明](reproduce/README.md)。

## 使用交付文件

从分子输入重新计算、从已有记录复核图表和编译论文分别使用以下材料。各包可以单独解压到空目录。

* **计算源码和数据包** `df-rhf-precision-source-data-019875a.tar.xz` 包含修改后的 BAGEL 1.2.0（源码版本 `019875a`）、GEMMul8 3.5.7 原版和实测的 `gram512` 版、基组、分子输入、日志和 TPE 轨道。按包内英文 README 配置依赖，用 `workflow/build.sh` 构建 CPU 和 CUDA 版本，再用 [run_series.sh](../../tools/gpu/research/precision/run_series.sh) 从分子输入重跑五组主测。包内 `data/series/jobs.csv` 列出 77 次 SCF 和 7 次乘法检验的输入与日志。早期 TPE 对照的大型中间矩阵未随包分发。精确复算当时固定矩阵上的诊断还需要原始矩阵。
* **独立复核包** [reproduction.zip](reproduction.zip) 保存分子坐标、逐列范数、早期 30 次和五组主测 77 次 RHF 计算的标量记录、分析脚本和结果。按[复核说明](reproduce/README.md)重建表格和图件，无需安装 BAGEL 或使用 GPU。
* **论文源码**包含 `main.tex`、`references.bib`、生成的 `main.bbl`、四份表格宏和两幅矢量图。解压后在根目录连续运行三次 `pdflatex -halt-on-error main.tex` 即可编译。改动引文后需重新运行 BibTeX。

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
