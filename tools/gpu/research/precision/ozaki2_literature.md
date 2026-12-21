# 强相消下的 FP64 矩阵乘法与 Ozaki II 的精度

**文献调研与 BAGEL 密度拟合白化数据复核**　|　检索截至 2026 年 12 月 20 日

在密度拟合的限制性 Hartree–Fock（DF-RHF）计算中，CPU 和 GPU 都能在 23 步内把自洽场残差降到 $10^{-10}$ 以下，收敛后的总能量却仍可相差 $3.396\times10^{-7}\ E_{\mathrm h}$。如果改变三中心积分的白化方式，两端都采用更高精度的投影，这一差值又可以降到 $6.821\times10^{-12}\ E_{\mathrm h}$。这组[四苯乙烯独立收敛结果](../rhf_precision.md)提出了两个问题。给定完全相同的双精度输入，常规双精度矩阵乘法会损失多少精度？即使能把这一步算得非常准确，能量的误差还来自哪里？

## 摘要

**在矩阵乘法层面，已有专门的相消实验。** Rostovskis 和 Platonenko 将两个大小相近、符号相反的矩阵乘积相加。以 double-double 乘积为参照，原生 GPU 双精度矩阵乘法的相对 Frobenius 误差为 $2.3\times10^{-6}$，20 模 Ozaki II 为 $9.4\times10^{-16}$。同一算例只用 12 模，误差反而达到 $6.9\times10^{-4}$。最直接的这组数据出自[2026 年预印本第 8.3 节表 8](https://arxiv.org/html/2610.26945v1#S8.SS3)。更早的同行评审论文已经用 Ozaki I 研究过近似逆矩阵乘回原矩阵时的相消[〔Ootomo 等，2024〕](https://arxiv.org/pdf/2306.11975#page=8)。

**决定效果的是相消前保留了哪些低位。** 原生 FP64 的中间部分和需要反复舍入。Ozaki II 先将输入量化为整数，再用多组余数计算整数点积。只要没有整数溢出且重构范围充分，整数乘加本身可以精确完成。输入量化、有限精度重构和最终输出仍然会引入误差。两种算法计算的数学问题具有相同的相消程度，所引入的扰动不同[〔Ozaki 等，2026〕](https://arxiv.org/html/2504.08009v4)[〔Uchino 等，定理 2〕](https://arxiv.org/html/2602.02549v1#S4)。

**电子结构方面，现有研究覆盖了这一问题的不同环节。** 辅助库仑度量近奇异、按谱截断、在 DF 交换和电子结构计算中使用 Ozaki II 都有先例。公开工作通常以常规 FP64 为参照。在本次检索范围内，尚未找到在同一项分子 DF-RHF 研究中，固定两侧输入、用独立高精度参照量化白化点积的相消误差、分离度量构造误差，并继续追踪至独立收敛能量的完整对照。这一判断不能作为首创证明。

**BAGEL 的固定输入数据可以直接回答第一个问题。** 对四苯乙烯和噁唑各 96 个抽样列，以 binary128 累加再舍入至 FP64 的乘积为参照，16 模和 18 模在全部 189 个非零列上均优于 MKL 和 cuBLAS 的原生 FP64。另三列均为零。对四苯乙烯，18 模与原生 GPU 到参照的样本矩阵误差相差约 $3.47\times10^5$ 倍。单独替换上游度量逆平方根的重构方法仍能移动约 $4.69\times10^{-8}\ E_{\mathrm h}$，说明最终能量还受上游误差影响。本文第 5、6 节将这两类证据分开讨论。

**阅读顺序**　[直接实验](#evidence) · [误差来源](#theory) · [量子化学先例](#chemistry) · [从白化到能量](#propagation) · [固定输入复核](#sample) · [独立收敛](#scf) · [研究设计](#design) · [数据复算](#reproduce) · [文献索引](#references)

### 检索范围与证据取舍

围绕 `Ozaki scheme II`、`GEMMul8`、`cancellation`、`zero-cancellation`、`accurate dot product`、`fixed-point emulation`、`density fitting`、`Coulomb metric`、`Hartree–Fock` 和 `electronic structure` 等词交叉检索公开论文、arXiv 正文、出版社记录和开发者文档，并追查早期数值分析和密度拟合文献。本文为针对上述两个问题的专题综述，未对全部数据库进行穷尽检索。涉及论文版本变化时，节号和图表号以所链正文为准。文献中的性能和精度数据均为作者报告值。本次工作只对仓库已有记录做了独立算术复核，未重新执行 GPU、SCF 或论文基准。

判断一项工作能说明什么，首先要看其参照量。

| 参照量 | 可以回答的问题 | 仍需单独验证的内容 |
|---|---|---|
| 固定输入的精确点积或独立高精度点积 | 两种乘法谁更接近给定输入的数学乘积 | 输入在生成时损失了多少精度 |
| 一次舍入到 FP64 的高精度乘积 | 输出距理想 FP64 值有多远 | 很小的差值受参考舍入影响，正确舍入率需逐元素核对 |
| 常规 FP64 输出 | 更换计算方法后结果改变多少 | 两者中哪个更准确 |
| 两端各自收敛的能量和残差 | 在同一物理设置下能否满足收敛及一致性要求 | 共同数值偏差、基组误差和密度拟合近似误差 |

<a id="evidence"></a>

## 1　哪些实验直接检验了强相消

### 1.1　同一组矩阵上比较原生 FP64 与 Ozaki II

Rostovskis 和 Platonenko 在 Intel Arc Pro B60 上实现了基于 SYCL 和 oneMKL 的 Ozaki II。为使乘积中的大项相互抵消，他们构造分块矩阵[〔第 7 节及第 8.3 节〕](https://arxiv.org/html/2610.26945v1#S8.SS3)。

$$ A=\begin{bmatrix}X&X\end{bmatrix},\qquad B=\begin{bmatrix}Y\\-Y+2^{-30}Z\end{bmatrix}. $$

若按实数运算生成输入，矩阵乘积为

$$ AB=XY-XY+2^{-30}XZ=2^{-30}XZ. $$

大项 $XY$ 和 $-XY$ 的和为零，剩余项对先前丢失的低位很敏感。实际生成 $B$ 时，第二个分块本身也会舍入。因此检验乘法需要使用已经存储的 $A,B$ 计算参照，不能直接用理想构造式代替。作者在 GPU 上用 double-double 计算参照，输出为 $512\times512$，内维 $k=4096$。double-double 用两个双精度数表示一个高精度数，与 IEEE binary128 的有效位数、指数范围和舍入规则均有区别。

**表 1　人工强相消算例的实矩阵乘法误差**

| 算法 | 相对 Frobenius 误差 | 正确舍入占比，按原表 | 原生 GPU 误差 / 本行误差 |
|---|---:|---:|---:|
| 原生 GPU DGEMM | $2.3\times10^{-6}$ | 0.00% | 1 |
| 原生 CPU DGEMM | $7.2\times10^{-7}$ | 0.00% | 3.2 |
| Ozaki I，45 次矩阵乘法 | $1.2\times10^{-9}$ | 0.00% | $1.9\times10^3$ |
| Ozaki II，12 模 | $6.9\times10^{-4}$ | 0.00% | 0.0033 |
| Ozaki II，16 模 | $6.0\times10^{-9}$ | 0.00% | $3.8\times10^2$ |
| Ozaki II，20 模 | $9.4\times10^{-16}$ | 99.42% | $2.4\times10^9$ |
| Ozaki II，24 模 | $4.7\times10^{-17}$ | 100.00% | $4.9\times10^{10}$ |

误差及比例摘自[原文表 8 的 cancel 组](https://arxiv.org/html/2610.26945v1#S8.SS3)，末列由表内数值相除。DGEMM 表示双精度实矩阵乘法。这一例中从 12 模增至 20 模，算法由比原生 GPU 差约 300 倍变为误差小约 24 亿倍。作者也报告了复矩阵乘法的相消试验，原生 GPU 和 20 模 Ozaki II 的相对误差分别为 $3.2\times10^{-6}$ 和 $8.6\times10^{-16}$[〔表 13〕](https://arxiv.org/html/2610.26945v1#S8.SS5)。

这里有两处需要按表格限定结论。正文用从 20 模起能精确表示输入、只舍入一次来解释结果，但表 8 中 20 模的正确舍入占比为 99.42%，最大误差达到 $9.8\times10^5$ 个末位单位（ulp）。复数表 13 的 24 模一行显示 100.00%，同时最大误差为 14.45 ulp。百分数只保留两位小数，double-double 参照也有有限精度。原表支持范数误差大幅减小，不能由此推出给定模数对任意输入都能正确舍入。

同一论文还构造了另一类输入，使 $A$ 的每行都有一个元素比其他元素大 $2^{40}$ 倍。此时 16 模的最大逐元缩放误差为 $1.3\times10^{-10}$，原生 GPU 为 $1.8\times10^{-14}$。若只看相对 Frobenius 误差，16 模却为 $6.8\times10^{-16}$，优于原生 GPU 的 $2.2\times10^{-15}$[〔表 8 的 spike 组〕](https://arxiv.org/html/2610.26945v1#S8.SS3)。小元素在共享尺度下被量化掉时，整体范数可能主要由几个大元素决定。这也是下文同时列出整块范数和逐列验收的原因。

### 1.2　更早的直接先例与独立验证

Ootomo、Ozaki 和 Yokota 对正态随机矩阵 $A$ 求解 $AX=I$，得到近似逆或右逆 $X$。乘回时，接近零的非对角元来自正负项相消。他们另外计算相同 $A,X$ 的 double-double 乘积，从而把求解 $X$ 的误差和最后一次矩阵乘法的误差分开。足够多的 INT8 分块使相消项的误差低于常规 DGEMM[〔2024 年期刊论文，作者版第 4.2.2 节图 7〕](https://arxiv.org/pdf/2306.11975#page=8)。这项工作采用的是按有效位分块的 Ozaki I。论文中的分块数与 Ozaki II 的模数个数没有一一对应关系。

独立平台上的结果有助于判断这一现象是否依赖某一款 GPU。Huanyu Zhang 在 Apple M5 Pro 上用精确有理数核对 4096 阶实矩阵乘积的 64 个抽样元素。对均匀输入及指数分布参数 $\phi\leq2$ 的输入，作者报告 16 模的最大逐元缩放误差比 CPU DGEMM 小 40 至 56 倍。对最宽的 $\phi=4$，要到 18 模才优于 CPU[〔预印本第 4.2 节图 5〕](https://arxiv.org/html/2612.18788v1#S4.SS2)。这项测试扫描指数分布，没有单独控制相消强度。它的分母是逐元素的 $(\lvert A\rvert\lvert B\rvert)_{ij}$，表 1 的分母则是整个结果的 Frobenius 范数。两项改善倍数不能直接比较。

在更高精度的计算中，Kouya 还专门构造了相消点积，考察分段 Ozaki II 丢弃低位组的影响。只要截断了本可在相消后保留的信息，最终精度就会下降。作者将与相消有关的保护位写入精度选择公式[〔预印本式 (6)–(7) 及第 7 页〕](https://arxiv.org/pdf/2609.29554#page=6)。这里的目标是任意精度 LU 分解，不能把其中的分段参数当作双精度 GEMMul8 的模数建议。

<a id="theory"></a>

## 2　相消如何放大舍入误差，模数又控制什么

### 2.1　点积、条件数和误差上界

设 $x,y$ 是已经存入内存的两个 FP64 向量，长度为 $k$。先把这组输入视为确定的实数。对非零点积，定义

$$ s=x^{\mathsf T}y,\qquad v=\sum_{\ell=1}^k |x_\ell y_\ell|,\qquad \chi=\frac{v}{|s|}. $$

若各乘积同号，$\chi=1$。正负项几乎相抵时，$\chi$ 可以很大。$s=0$ 时应改报绝对误差，或在 $v>0$ 时用 $v$ 归一化。如果同时允许 $x,y$ 每一分量各有相同上限的相对扰动，两组一阶项各贡献一个 $\chi$，所以 [Ogita、Rump 和 Oishi 的式 (5.7)](https://ogilab.w.waseda.jp/ogita/math/doc/2005_OgRuOi.pdf#page=21)使用 $2\chi$ 作为条件数。下文称 $\chi$ 为相消比。

取二进制最近舍入的单位舍入误差 $u=2^{-53}$。对不发生上溢或下溢的经典点积，Jeannerod 和 Rump 给出了不依赖加法次序的界[〔2013 年论文〕](https://doi.org/10.1137/120894488)。

$$ |\widehat{s}-s|\leq ku\,v,\qquad \frac{|\widehat{s}-s|}{|s|}\leq ku\chi. $$

这是最坏情况上界。将它应用于矩阵乘法，各元素都有 $|\widehat C-AB|\leq ku|A||B|$，其中矩阵绝对值逐元素取，两个矩阵之间仍做通常的乘法。实际实现会采用分块、树形归约或融合乘加（FMA）。即使乘加只舍入一次，后续累加仍可能反复舍入。用 $u\chi$ 估计典型误差需要实测支持，不能直接从上界中删去 $k$。

对 $v>0$ 的点积，令 $\beta=|\widehat s-s|/v$。则相对误差恰为 $\chi\beta$。对一列或一块取二范数或 Frobenius 范数时，相应系数是各点积 $\beta$ 以 $v^2$ 加权的均方根。[Higham 和 Mary 第 3 节](https://www-pequan.lip6.fr/~tmary/doc/SharperProbAna.pdf#page=12)给出了递归求和的概率界。在输入独立有界、一侧均值为零、舍入误差条件均值为零等假设和相应的长度与概率条件下，其主项可为 $O(u)$。DF 积分和度量矩阵没有经过这些假设的检验。[论文第 4.2 节的实测](../../../../papers/df-rhf-precision/reproduce/results/scales.csv)因此直接检查 $\beta$ 的加权均方根与 $u$ 的比值。

一个可手算的例子有助于区分相消本身与先前的舍入。按最近舍入、遇中点取偶数的规则，依次累加 $2^{53},1,-2^{53}$。第一次加法将 $2^{53}+1$ 舍入回 $2^{53}$，随后相减精确得到零。若先将两个大项相加，再加 1，结果正好等于 1。第一次计算中丢失的低位出现于形成部分和时，最后一次减法即使完全精确也无法恢复。

### 2.2　提高点积精度有几条不同途径

| 方法 | 保存低位的方式 | 重要限制 |
|---|---|---|
| 改变求和顺序、成对归约 | 减少部分路径上的舍入次数 | 效果依赖符号、次序和归约树 |
| Dot2、DotK 等补偿点积 | 利用无误差变换回收乘法和加法的残差 | 需控制编译器重排及上下溢，普通补偿求和可能遗漏乘法误差 |
| Ozaki I | 将操作数拆成多块，使选中的分块乘积可以精确计算 | 舍弃的低位交叉项及分块结果的累加方式影响精度 |
| Ozaki II | 以多组余数表示定点整数，重构整个量化点积 | 量化、模积覆盖范围、整数累加和重构精度均有限制 |
| 精确累加器或任意精度参照 | 精确保留乘积及其和，或对误差作显式控制 | 时间和存储开销适合小规模或抽样复核 |

例如，令 $\gamma_k=ku/(1-ku)$。在 $ku<1$、点积非零、无相关上下溢等假设下，Dot2 的相对误差满足[原文推论 5.7](https://ogilab.w.waseda.jp/ogita/math/doc/2005_OgRuOi.pdf#page=21)中的界

$$ \frac{|\widehat s_{\mathrm{Dot2}}-s|}{|s|}\leq u+\gamma_k^2\chi. $$

这个式子说明，完全使用双精度指令也能减小相消误差。原文的 GenDot 方法还能生成具有预定相消程度的测试输入[〔第 6 节〕](https://ogilab.w.waseda.jp/ogita/math/doc/2005_OgRuOi.pdf#page=25)。Ozaki I 将类似的无误差变换推广到矩阵乘法[〔2012 年原文〕](https://doi.org/10.1007/s11075-011-9478-1)。因而，比较 Ozaki II 与普通 DGEMM 时，应把输入和输出格式、内部累加方式分开描述。

### 2.3　Ozaki II 何时可以精确计算整数点积

设 $a,b$ 为缩放和量化后得到的有符号整数向量，$p_1,\ldots,p_m$ 两两互素，模积为 $P=\prod_{\ell=1}^m p_\ell$。对每个模数计算的余数满足

$$ r_\ell=\left(\sum_{i=1}^k (a_i\bmod p_\ell)(b_i\bmod p_\ell)\right)\bmod p_\ell=(a^{\mathsf T}b)\bmod p_\ell. $$

中国剩余定理（CRT）给出模 $P$ 意义下的唯一解。若 $|a^{\mathsf T}b|<P/2$，可从中心区间唯一恢复有符号点积。若已知 $|a_i|\leq2^{b_A}$、$|b_i|\leq2^{b_B}$，一个便于估算的充分条件是

$$ 2k\,2^{b_A+b_B}<P. $$

两端平均分配位数时，每增加一个接近 8 位的模数，单侧可用的定点位数约增加 4 位。式中 $k$ 也占用一部分重构范围。实际缩放可以利用行列范数或绝对乘积估计，得到更紧的条件[〔Ozaki 等，式 (14)–(18)〕](https://arxiv.org/html/2504.08009v4)。

模积范围与单个 INT32 累加器的范围需要分别满足。若两侧居中余数的绝对值均不超过 128，一个保守条件为 $k\,128^2\leq2^{31}-1$。对 TPE 的 $k=2876$，最坏绝对和为 47,120,384，远低于有符号 INT32 的上限。更长的收缩可能需要分段。若分段后先各自变回浮点再相加，段间相消会重新受到浮点舍入影响。

### 2.4　整数乘加精确时还剩多少误差

令量化并恢复尺度后的实向量为 $\widetilde x=x+\Delta x$ 和 $\widetilde y=y+\Delta y$，满足 $\|\Delta x\|_\infty\leq\delta_x$、$\|\Delta y\|_\infty\leq\delta_y$。由点积展开和三角不等式可得

$$ |\widetilde x^{\mathsf T}\widetilde y-s|\leq \delta_x\|y\|_1+\delta_y\|x\|_1+k\delta_x\delta_y\equiv E_q. $$

对向零截断还可以收紧上式。将差分写成 $(x-\widetilde x)^{\mathsf T}y+\widetilde x^{\mathsf T}(y-\widetilde y)$，再用 $|\widetilde x|\leq|x|$，即可去掉 $k\delta_x\delta_y$。这一步依赖截断方向。

在整数计算及重构精确、结果处于正常数范围、最后只向 FP64 舍入一次的理想模型下，有

$$ |\widehat s-s|\leq(1+u)E_q+u|s|. $$

因此 $|s|$ 很小时，量化误差仍可能主导相对误差。若某个实现用有限精度浮点数重构 CRT，还须加入重构误差。下列工作分别回答了实际实现中的几个问题。

- **有限精度重构。** Uchino、Ozaki 和 Imamura 在[第 2.1 节](https://arxiv.org/html/2602.02549v1#S2.SS1)限定了 accurate 模式。[定理 2 式 (21)](https://arxiv.org/html/2602.02549v1#S4)分开处理截断和浮点重构。前两项含 $t=1/\sqrt{32(P-1)}$，式 (26) 给出更保守的估计。本文的[白化测试](full_product.cc)通过 [GPU 封装](../../../../src/gpu/ozaki2.cuh)采用 GEMMul8 3.5.7 的[快速缩放](https://github.com/RIKEN-RCCS/GEMMul8/blob/v3.5.7/src/oz2/scaling/fast/calc_sft.hpp)和[整数树重构](https://github.com/RIKEN-RCCS/GEMMul8/blob/v3.5.7/src/oz2/undo_scaling/crt_tree.hpp)，不能直接代入该定理。对相同模积，理想快速缩放的 $T=\sqrt{(P-1)/2}$ 满足 $t=1/(8T)$。这只说明两种截断界有共同的模积依赖。[附录 A 的复算数据](../../../../papers/df-rhf-precision/reproduce/results/modulus_scan.csv)分列理想界和实测误差的变化倍数。
- **缩放方式。** Kawakami 和 Takahashi 指出早期快速缩放公式会受输入整体尺度影响，给出改进公式并用 double-double 参照测试。后者已进入 [GEMMul8 3.1.0 发布记录](https://github.com/RIKEN-RCCS/GEMMul8/releases/tag/v3.1.0)。旧公式的失效例不能直接归到项目使用的 3.5.7 版[〔修订稿〕](https://arxiv.org/abs/2606.29129)。
- **匹配常规 FP64 的误差界。** Brower、Caday 和 Gunnels 考察 $w_i=x_i y_i$ 以及 $\|x\|_\infty\|y\|_\infty/\|w\|_1$。两端最大元素是否出现在同一内指标上，会影响定点量化所需的额外位数。这个比值只涉及大小，$\chi$ 还取决于各项的符号。即使达到了浮点点积的最坏误差界，也不保证每个结果都优于常规 FP64[〔表 1 和第 3 节〕](https://arxiv.org/html/2611.19008v1#S3.SS1)。
- **给定目标误差后选模数。** Carson 和 Ma 在理想重构模型下把上述量化界推广到矩阵的行、列，并允许两侧使用不同的定点位数。其做法要求同时满足精度和重构容量约束，按此选择最少的整数矩阵乘法次数[〔第 3 节式 (21)–(25)〕](https://arxiv.org/pdf/2612.11504#page=8)。这一思路可以借鉴，具体误差界仍须与采用的量化和重构实现匹配。

[GEMMul8 主线说明](https://github.com/RIKEN-RCCS/GEMMul8/blob/main/README.md#accuracy-guidelines)把实数 INT8 的 12、14、16、18、20 模分别列为约 47、55、62、70、77 个有效定点位。它们是经验值。表 1 中另一实现对 $k=4096$ 的 16 模列出 55 位。跨库比较时须记录缩放规则、模数表、内维和重构实现，不能仅对齐模数。

### 2.5　一个需要保留的反例

Erzheng Zhang 考察了分块三角求逆。即使每个矩阵乘积都能通过按行列最大值缩放的 B 类误差测试，若相互抵消的对角尺度落在收缩的内指标上，量化仍可能破坏最后的逆矩阵。对 H100 上 $n=8192$、二进制指数跨度为 64 的试验，原生 FP64、固定 14 模 GEMMul8、先以二的幂均衡再用 14 模的逆矩阵相对 Frobenius 误差依次为 $2.9\times10^{-15}$、$7.1\times10^{-2}$ 和 $2.0\times10^{-15}$[〔论文摘要〕](https://arxiv.org/abs/2611.31030)[〔正文表 II〕](https://borowiecki.dev/pdf/2611.31030#page=6)。这是对角缩放与收缩顺序的反例。它提醒我们，即使某个乘法通过了自身误差测试，也要核对该乘积随后参与计算的物理量。

<a id="chemistry"></a>

## 3　量子化学文献已经验证了哪些步骤

### 3.1　辅助基的线性相关与度量的处理

Skylaris 等在讨论 RI-J 时已指出辅助库仑度量常接近奇异，求解时须避免零空间对结果的污染[〔2000，第 233 页〕](https://www.unige.ch/sciences/chifi/publis/refs_pdf/ref00692.pdf#page=5)。Ren 等在数值原子轨道的 RI-V 实现中先剔除单中心冗余，再对全分子的辅助度量作奇异值截断[〔2012，第 4.2 节〕](https://nomad.fhi.mpg.de/uploads/publications/th/NJP-14-053020-2012a.pdf#page=22)。Pedroza-Montero 等指出，有限精度下病态的拟合矩阵甚至可能丧失正定性，并研究了预条件 MINRES 求解[〔2020，期刊摘要〕](https://doi.org/10.1021/acs.jctc.9b01212)。

这些文献讨论应保留哪些方向以及如何求解。即使固定了保留子空间，计算投影或重构逆平方根时仍可能丢失低位。分解式求值已有实现先例。[PySCF 的 cholesky_eri 和 _eig_decompose](https://pyscf.org/_modules/pyscf/df/incore.html#cholesky_eri)可用 Cholesky 三角求解，也可按特征值截断并形成带权特征向量后乘三中心积分。先把权重乘入特征向量、先投影后乘权重、显式形成对称逆平方根，这三种求值顺序的舍入位置不同。

与相消最直接相关的化学先例来自 Förster 和 Visscher。他们讨论了原子对密度拟合（PADF）中分处远端的弥散轨道。两轨道的乘积集中在中间区域，局限在两端原子上的辅助函数可能只能用尾部描述它，导致拟合系数很大。将库仑势变换回 AO 乘积空间时，异号贡献需要精细相消。作者明确指出这会影响 SCF 密度矩阵和本征值，并讨论了投影去除部分虚空间的处理[〔2020 年论文，文献 202 所在段〕](https://doi.org/10.1021/acs.jctc.0c00693)。这项先例已经把密度拟合中的相消与 SCF 联系起来。它研究的是局域拟合与回变换，本文的 BAGEL 算例研究全局拟合中固定输入的白化乘积。

### 3.2　采用 Ozaki 算法的电子结构研究

**表 2　电子结构方法中的精度对照及其适用范围**

| 研究 | 计算与对照 | 能说明什么 |
|---|---|---|
| [Dawson 等，2024](https://doi.org/10.1021/acs.jctc.4c00938) | 对给定平均场哈密顿量做密度矩阵纯化，分别改变乘法、累加及存储精度，测试分块式 Ozaki 算法 | 同一算子中各步骤的精度要求不同。该文早于 Ozaki II |
| [Huang、Shao、Hammond，2026](https://doi.org/10.1021/acs.jpca.6c00225) | GPU4PySCF 的 DF 交换构造，主测试使用 cuBLAS 分块定点模拟，以 H100 常规 FP64 为参照 | [作者版表 3、4 及图 2](https://arxiv.org/html/2601.08077v3)报告收敛能差小于 $10^{-7}\ E_{\mathrm h}$。另测 ozIMMU 和 GEMMul8，未列详细数据 |
| [Liu 等，PEARC 2026](https://doi.org/10.1145/3785462.3815862) | MuST 的 LSMS 方法研究 FeNi₃，GEMMul8 从 10 到 18 模，按偶数取值 | [图 1、表 1](https://arxiv.org/html/2603.29975v1)比较相对原生 FP64 的格林函数及物理量。积分后的总能变化可远小于局部格林函数偏差 |
| [NVIDIA cuEST 技术文档](https://docs.nvidia.com/cuda/cuest/gemm_emulation.html) | 110 原子分子，HF/def2-TZVP，def2-universal-jkfit。图 3 固定 I 的分块数，改变 II 的模数 2–14 | 检查交换能、交换矩阵与 FP64 的偏差。图 4 刻意把轨道梯度阈值设为 $10^{-15}$ 并限制 35 步，用于比较迭代行为 |
| [Kawai、Ozaki、Ōno，2026，OpenMX v2](https://arxiv.org/html/2611.11860v2) | 216 个 Si 原子，其中一个有位移。实用收敛测试用 $10^{-8}\ E_{\mathrm h}$ 的 SCF 判据 | 表 8 中 GEMMul8 与 cuBLAS 总能差不超过 $2\times10^{-12}\ E_{\mathrm h}$，力各分量差不超过 $7\times10^{-12}\ E_{\mathrm h}/a_0$。一组 RTX 5080 作业有 177 次复矩阵乘法回退 |
| [Le 等，2026，PbS 相对论 CCSD](https://arxiv.org/abs/2611.06533v2) | 固定 DIRAC 双精度积分和振幅，改变张量收缩精度 | [图 5](https://zga-arxiv.unionpdf.com/pdf/2611.06533#page=9)比较相关能与原生复双精度之差，未研究振幅迭代的误差传播 |

cuEST 文档还说明，密度拟合导数中的三指标积分拟合、轨道变换和度量收缩等环节可以分别使用定点模拟。不能把这些功能一概认定为 Ozaki II，也不能声称在 DF 或 SCF 中采用 Ozaki II 本身具有首创性。

上述工作常把常规 FP64 设为参照，直接回答了精度模拟是否能保持既有结果。若要判断常规 FP64 本身是否丢失了影响物理量的低位，需要第三种独立参照。关于积分求值、格点、相关方法和能量导数的研究，另见[量子化学数值精度综述](quantum_chemistry_precision.md)。

<a id="propagation"></a>

## 4　从三中心积分的白化到 RHF 能量

### 4.1　同一密度拟合近似有不同的数值求值方式

用 $P,Q$ 表示辅助函数，用 $\mu,\nu$ 表示原子轨道。令 $V_{PQ}=(P|Q)$ 为两中心库仑度量，$B_{P,\mu\nu}=(P|\mu\nu)$ 为三中心积分。对 $V$ 作特征分解并只保留 $\lambda_i>\tau$ 的特征对，记保留的特征向量矩阵为 $U_r$，相应特征值对角阵为 $\Lambda_r$。记 $D_r=\Lambda_r^{-1/2}$，则截断伪逆、对称逆平方根和分步投影因子分别为

$$ V_\tau^+=U_rD_r^2U_r^{\mathsf T},\qquad M=U_rD_rU_r^{\mathsf T},\qquad W=D_rU_r^{\mathsf T}. $$

由于 $U_r^{\mathsf T}U_r=I_r$，两个白化结果在精确算术下给出同一组拟合双电子积分。

$$ G=B^{\mathsf T}V_\tau^+B=(MB)^{\mathsf T}(MB)=(WB)^{\mathsf T}(WB). $$

$MB$ 与 $WB$ 的辅助坐标不同，甚至行数也可能不同。比较两条路径应选取对应的 Gram 矩阵、固定密度的库仑和交换矩阵或相同轨道的能量。若只想判断一次乘法的精度，就应固定同一份 $M$ 与 $B$。这些比较不能相互替代。

### 4.2　误差从哪一步进入

设 $M,B$ 是目标矩阵，存入内存时分别已有误差 $\Delta M,\Delta B$，最后一次乘法又产生 $E_{\rm mul}$。有如下恒等式。

$$ \widehat L-MB=(\Delta M)B+M(\Delta B)+(\Delta M)(\Delta B)+E_{\rm mul}. $$

固定输入的高精度点积只能直接检验 $E_{\rm mul}$。改用 $D_r(U_r^{\mathsf T}B)$ 能避开显式重构 $M$ 和左侧旋转，但仍需准确求投影 $U_r^{\mathsf T}B$，特别是小特征值对应的行随后还要乘以较大的 $\lambda_i^{-1/2}$。截断位置附近保留了哪个子空间、特征对有多准确，也需要另行检查。

对同一坐标表示写 $\widehat L=L+\Delta L$，拟合积分的变化满足

$$ \Delta G=L^{\mathsf T}\Delta L+(\Delta L)^{\mathsf T}L+(\Delta L)^{\mathsf T}\Delta L. $$

这说明白化误差可以一阶进入拟合积分。若变化只对应精确正交旋转，内积不变，故不能只据 $\|\Delta L\|_F$ 预测能量变化的大小或符号。

### 4.3　为什么两个 SCF 残差都很小，能量仍可能不同

取闭壳层自旋求和密度 $D=2C_{\rm occ}C_{\rm occ}^{\mathsf T}$，$J[D]$ 和 $K[D]$ 为库仑、交换矩阵。固定单电子哈密顿量、核排斥能和 $D$ 时，由 RHF 能量表达式直接得到

$$ \Delta E(D)=\tfrac12\operatorname{Tr}\!\left[D\left(\Delta J[D]-\tfrac12\Delta K[D]\right)\right]. $$

对同一组积分，收敛解附近允许的轨道旋转使能量的一阶变分消失。这里改变的是构造 $J,K$ 的积分，右侧一般仍有一阶贡献。若每一步反复使用同一份有偏差的 $L$，SCF 可以对这份积分收敛。残差变小本身不能消去已经写入积分的误差，误差也不必随迭代步数单调增长。下列两组实验分别检验乘法和收敛能量。

<a id="sample"></a>

## 5　BAGEL 的固定输入白化实验

### 5.1　输入和参照

[项目原记录](README.md)、[逐列数据](columns.csv)和[运行信息](../rhf_whitening.json)给出了四苯乙烯（TPE）和噁唑（Oxazole）的两个样本。TPE 采用项目生成的单体构型，轨道基组为 aug-cc-pVDZ，辅助基组为 aug-cc-pVDZ-JKFIT，有 778 个 AO 和 2876 个辅助函数。噁唑有 142 个 AO 和 526 个辅助函数，单线程生成 CPU 输入，仅用作固定输入对照。主测使用 8 个 Xeon Silver 4310 物理核、单张 RTX 3090、CUDA 12.9 与 GEMMul8 3.5.7。

[主机检查程序](../check_whitening.cc)按 AO 编号取 32 个对角列、32 个相邻编号列和 32 个半索引列。每个方法使用同一份已存储的 FP64 矩阵 $M,B$，每个样本列包含全部辅助方向。[GPU 检查程序](../check_whitening.cu)让 Ozaki II 在两个面板上依次经历首次编码和度量复用。参照 $R$ 由主机把两个输入提升到 binary128、逐项乘加，最后对每个完整点积舍入到 FP64 得到。相消指标的分子另以 FP64 估计。

定义整块相消比和相对于舍入参照的矩阵误差如下。

$$ \chi_F=\frac{\|\,|M||B|\,\|_F}{\|R\|_F},\qquad e_{\rm rel}=\frac{\|\widehat L-R\|_F}{\|R\|_F}. $$

这两个量由各列范数的平方和开方求得。$\chi_F$ 只衡量这组输入在给定表示中的相消，和度量矩阵的谱条件数 $\kappa_2(V)$ 不同。TPE 的 $\chi_F$ 为 $2.246\times10^5$，噁唑为 $7.338\times10^3$。

**表 3　两个分子样本的相对 Frobenius 误差和逐列验收**

| 方法 | TPE 相对误差 | TPE 超限 / 仅绝对通过 | 噁唑相对误差 | 噁唑超限 / 仅绝对通过 |
|---|---:|---:|---:|---:|
| MKL FP64 | $3.477\times10^{-11}$ | 45 / 36 | $1.226\times10^{-12}$ | 15 / 23 |
| cuBLAS FP64 | $3.855\times10^{-11}$ | 45 / 36 | $1.060\times10^{-12}$ | 6 / 26 |
| Ozaki II 12 模 | $6.058\times10^{-9}$ | 82 / 11 | $1.439\times10^{-10}$ | 89 / 7 |
| Ozaki II 14 模 | $2.973\times10^{-11}$ | 50 / 41 | $7.604\times10^{-13}$ | 0 / 5 |
| Ozaki II 16 模 | $4.670\times10^{-14}$ | 0 / 0 | $1.019\times10^{-15}$ | 0 / 0 |
| Ozaki II 18 模 | $1.111\times10^{-16}$ | 0 / 0 | $1.032\times10^{-17}$ | 0 / 0 |
| Ozaki II 20 模 | $4.745\times10^{-18}$ | 0 / 0 | $9.792\times10^{-20}$ | 0 / 0 |
| GPU 补偿点积 | 0 | 0 / 0 | 0 | 0 / 0 |

每组计数的分母为 96。第一项是 `failed`，第二项是 `abs_fallback`。按[项目规则](../../../../docs/gpu/REFERENCE.md#accuracy-criteria)，给定结果 $Y$ 和参照 $R$，对整块和各列分别要求

$$ \|Y-R\|\leq\max\!\left(10^{-12}\max(\|Y\|,\|R\|),10^{-12}\right). $$

整块取 Frobenius 范数，列取欧氏范数。TPE 的整块检查中，两种原生 FP64、12 模、14 模均超限。噁唑的整块检查中，两种原生 FP64 和 12 模超限。其余整块结果均通过，整块 `abs_fallback` 均为零。TPE 三列全零，纳入验收，计算误差倍数时排除。抽样中对角列占三分之一，不能将 45/96 解释为全部 275,961 个保留 AO 对的失效率。

![TPE 的 96 列白化误差与逐列容差之比，按 AO 对取样方式分组](tpe_whitening.png)

**图 1　TPE 中相同 AO 对上的原生 GPU 与 18 模白化。** 图来自[项目原记录](README.md)。每条竖线连接同一列的两次计算，纵轴是误差除以该列容差。原生 GPU 的 32 个对角样本全部超限，18 模全部通过。14 模虽未画出，但表 3 显示其整块误差比原生 GPU 小，超限列反而更多。

### 5.2　相消能解释多少原生 FP64 误差

对每个非零列 $j$，用 $b_j$ 表示原始三中心积分列，定义

$$ \eta_j=\frac{\|\widehat L_j-R_j\|_2}{u\|\,|M||b_j|\,\|_2}. $$

这里除掉了各列绝对乘积的规模。若大小相差悬殊的列具有相近的 $\eta_j$，则用 $u\|\,|M||b_j|\,\|_2$ 估计原生 FP64 的典型绝对误差具有经验依据。

**表 4　189 个非零样本列的归一化误差**

| 方法 | 最小值 | 中位数 | 最大值 |
|---|---:|---:|---:|
| MKL FP64 | 0.546 | 1.270 | 2.216 |
| cuBLAS FP64 | 0.646 | 1.273 | 2.226 |
| Ozaki II 12 模 | 131 | 252 | 3053 |
| Ozaki II 14 模 | 0.723 | 1.213 | 16.54 |
| Ozaki II 16 模 | $7.19\times10^{-4}$ | $1.99\times10^{-3}$ | $4.87\times10^{-2}$ |
| Ozaki II 18 模 | $3.93\times10^{-7}$ | $4.50\times10^{-6}$ | $1.06\times10^{-4}$ |

表 3、4 为本报告用 [CSV](columns.csv) 复算的结果。两种原生实现的中位数接近，分体系后仍有差别。cuBLAS 的 TPE 中位数为 1.404，噁唑为 1.142。TPE 的 $u\chi_F=2.493\times10^{-11}$，与实测的 $3.855\times10^{-11}$ 同量级。经典最坏界中的 $ku\chi_F$ 却约为 $7.17\times10^{-8}$。这解释了为何不能把经验系数 1.27 当作严格上界，也不能据两种分子的相关性断言所有误差都由相消单独决定。

14 模在 189 个非零列中有 91 列同时优于两种原生实现，16 和 18 模均达到 189 列。16 模已通过两个样本的固定输入验收，因而这里的证据并不要求所有计算一律用 18 模。

### 5.3　参照本身的舍入能否改变结论

样本中有些误差低于 $2^{-53}$，补偿点积甚至为零。要判断这些数值的含义，令 $C=MB$ 为已存 FP64 输入的精确实数乘积，$H$ 为 binary128 累加结果，$R$ 为 $H$ 再舍入至 FP64 的结果。在最近舍入、无相关上下溢的假设下，两个 FP64 数的乘积最多需要 106 位有效数字，binary128 的 113 位足以精确表示。每一项至多经过 $k-1$ 次非平凡加法舍入。令 $u_{128}=2^{-113}$ 及 $\gamma^{(128)}_n=nu_{128}/(1-nu_{128})$，由三角不等式可得

$$ \|R-C\|_F\leq\frac{u}{1-u}\|R\|_F+\gamma^{(128)}_{k-1}\|\,|M||B|\,\|_F\equiv\rho. $$

第一项来自最后一次舍入，用 $\|H\|_F\leq\|R\|_F/(1-u)$ 消去了未知的 $H$。第二项来自 binary128 累加。用 CSV 中估计的绝对乘积范数代入，对 TPE 样本有 $\rho\approx5.05\times10^{-16}$。令 $e_a=\|Y_a-R\|_F$，则相对精确实数乘积的绝对误差落在下列范围内。

$$ \max(0,e_a-\rho)\leq\|Y_a-C\|_F\leq e_a+\rho. $$

TPE 中 $e_{\rm GPU}=1.752\times10^{-10}$，$e_{18}=5.051\times10^{-16}$。将参照误差向最不利的方向计入，$(e_{\rm GPU}-\rho)/(e_{18}+\rho)$ 仍约为 $1.73\times10^5$。噁唑的同一估计约为 $8.73\times10^3$。这是本报告按舍入模型所作的保守估算，列范数和绝对乘积范数均来自有限精度统计，未用区间算术认证。**高模数显著改善这两组固定输入乘积的判断对最后一次参考舍入不敏感。** 18 模和 20 模之间的真实误差倍数则不能简单以表 3 相除，更不能由列范数推断逐元素正确舍入率。

<a id="scf"></a>

## 6　从固定输入到独立收敛，哪些差异已经分离

### 6.1　第 0 步和对称逆平方根

[固定轨道试验](../rhf_initial.md)将 CPU 第 0 步轨道、单电子项和度量因子固定，仅替换三中心积分的生成端。经补偿收缩，电子能变化约 $2.0\times10^{-13}\ E_{\mathrm h}$。另在同一 GPU 上固定 12 模交换，把原生白化改为 18 模，第 0 步总能量变化 $+1.119784\times10^{-7}\ E_{\mathrm h}$。固定原生白化，只将交换从 12 模增至 14 模，变化为 $-7.003\times10^{-11}\ E_{\mathrm h}$。这几项对照支持优先排查白化。第 0 步是初猜 Fock 对角化后首次用占据轨道求值，不能代替收敛能量。

继续向前检查 $M$ 的生成。固定同一份特征对和缩放矩阵 $X=U_r\Lambda_r^{-1/4}$，以分段矩阵乘法和 binary128 合并形成独立参照。计算 $XX^{\mathsf T}$ 时，MKL 与 20 模 Ozaki II 的相对 Frobenius 误差分别为 $7.999\times10^{-16}$ 和 $4.624\times10^{-21}$，均通过项目矩阵门限。把这两份 $M$ 分别交给同一 GPU RHF，收敛能量却相差 $4.69004\times10^{-8}\ E_{\mathrm h}$[〔固定特征对重构试验〕](../metric_spectral.md)。该试验隔离了重构的影响，仍未给出精确总能量。

### 6.2　独立收敛和共同偏差

**表 5　TPE 同一物理输入下的收敛能量对照**

| 度量处理和计算方式 | CPU 总能量 / $E_{\mathrm h}$ | GPU 总能量 / $E_{\mathrm h}$ | 绝对差 / $E_{\mathrm h}$ | 超限次数 / 对照次数 |
|---|---:|---:|---:|---:|
| 两端独立生成度量，原生 FP64 | −996.30033639599515 | −996.30033605644030 | $3.396\times10^{-7}$ | 3 / 3 |
| 同源对称度量，常规 CPU 对 18 模白化 GPU | −996.30033639599515 | −996.30033643030447 | $3.431\times10^{-8}$ | 3 / 3 |
| 同源对称度量，补偿 CPU 对同一 GPU | −996.30033643029401 | −996.30033643030447 | $1.046\times10^{-11}$ | 0 / 3 |
| 两端独立谱白化，补偿 CPU 对增强精度 GPU | −996.30033638090026 | −996.30033638090708 | $6.821\times10^{-12}$ | 0 / 3 |

数据来自[同源度量对照](../rhf_whitening.md)和[独立求度量对照](../rhf_precision.md)。各端均在 23 步满足 $r_{\rm SCF}<10^{-10}$。同一 CPU 终值分别与三次 GPU 独立启动的终值比较，第二、三行复用同一组 GPU 结果。每次按 $|\Delta E|\leq10^{-9}\ E_{\mathrm h}$ 验收，所有能量项的 `abs_fallback` 为零。第二、三行的 CPU 还改变了库仑收缩顺序，第一、四行之间同时改变了多项算法和精度设置。四行不构成单一模数的扫描。

第三行和第四行两端各自相差很小，横向比较两套方法的 CPU 结果却移动了约 $4.94\times10^{-8}\ E_{\mathrm h}$，GPU 结果也有近乎相同的移动。共享的对称度量可能带来共同偏差，因此两端相符不足以认证绝对准确性。

本例对 $V$ 按 $10^{-8}$ 截断，丢弃 2 个方向，保留 2874 个方向，保留谱条件数约为 $2.56\times10^{11}$。GPU 对保留空间的白化关系计算残差 $F=WVW^{\mathsf T}-I_r$，再按 $W\leftarrow(I_r-F/2)W$ 更新。精确算术下新残差为 $-3F^2/4+F^3/4$。主机独立复查得到，CPU 未校正因子的相对残差为 $4.190\times10^{-8}$，GPU 自行生成度量并两次校正后为 $2.689\times10^{-13}$。前者未通过矩阵验收，后者通过。另一次未校正的分步投影已经给出相近能量，因此不能把全部能量改善归到残差校正[〔谱白化和独立核验〕](../metric_spectral.md)。

### 6.3　精度和代价需要在同一形状下评价

[面板计时](../rhf_whitening.md)另取 $(2876\times2876)(2876\times3936)$ 的常驻显存输入。预热后轮换顺序测 9 组，原生 cuBLAS、18 模每次重编码、18 模复用度量的中位数分别为 119.848、8.333 和 7.480 ms。复用时该乘法约快 16.02 倍。计时不含传输、首次工作区分配、积分生成及后续布局转换，面板也大于精度抽样块。独立原生 GPU 与增强谱白化 GPU 的整个 RHF 模块中位数分别是 38.33 和 5.12 s，前者含导出轨道，后者还有其他算法变化。面板加速比、整次 RHF 加速比和误差降低倍数应分别报告。

<a id="design"></a>

## 7　后续研究怎样区分相消、量化和上游误差

目前最有依据的研究问题是，在高斯基全局 DF 中，哪些三中心积分投影会使常规 FP64 的舍入影响目标物理量，如何在保持同一拟合空间的条件下，以尽量低的计算代价控制误差？下列实验设计尚未在本报告中执行。

1. **先把相消和指数跨度分开。** 固定 $|x_i|,|y_i|$，仅改变符号及共同置换的次序，分别比较相消与归约顺序。另取对角元素为二的整数次幂的矩阵 $S$，比较 $AB$ 与 $(AS)(S^{-1}B)$。只要缩放没有越出可表示范围，每个乘积及其绝对值都不变，行列共享尺度下的量化难度却会改变。这组对照可以直接检验定点量化对内指标尺度的敏感性。
2. **给真实输入建立独立参照。** 分层抽样之外再从全部保留 AO 对中等概率抽样，记录抽样概率。涵盖普通基组、弥散增强基组和不同构型。逐层固定 $V$、保留投影、$M$、$B$、密度和轨道。对小体系用精确累加器或足够宽指数范围下的精确乘积及 [MPFR 的 mpfr_sum](https://www.mpfr.org/mpfr-current/mpfr.html#Arithmetic-Functions)复核。分别报告未舍入高精度值的前向误差、与一次正确舍入 FP64 的差和逐元素命中率。
3. **再沿 RHF 计算顺序逐步替换。** 仅换白化乘法、仅换 $M$ 的重构、改为分步投影、再打开残差校正。每一步都交叉比较固定密度的 $J,K$ 和能量，以及独立收敛结果。另做特征值靠近截断阈值的构型扫描，记录保留秩与子空间投影的变化，避免混入截断跳变。
4. **以误差要求选择模数。** 同时考察 $\chi_F$、每行每列的指数跨度、量化残差和目标误差。完整计算 $|M||B|$ 的成本与一次矩阵乘法相当，可先用少量代表列或低成本上界筛查，再对风险较高的面板做更精确的复核。用独立分子验证误判率、超限数、耗时和显存。18 模只是当前样本中已验证的选项。
5. **把下游检验扩展到多态。** 固定活性空间、态平均权重、位移、截断和收敛条件，先按态重叠识别对应态。各自计算能隙后再比较。中间轨迹、最终态能量与能隙、原子梯度及耦合分别核对。现有 TPE 白化结果不能代替这些检验。

<a id="reproduce"></a>

## 附录 A　复算本文的统计量

在本文件所在目录运行 `python3 -B audit.py`，可核对既有数据、逐项验收及同源度量下的三次能量比较。下面的标准库代码独立计算本文新增的相消比、参照舍入估算和归一化统计量。输入为 [columns.csv](columns.csv)，不需要 GPU，也不生成文件。

```python
import csv
from math import hypot
from statistics import median

with open("columns.csv", encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
u, u128 = 2.0**-53, 2.0**-113
methods = ["cpu_fp64", "gpu_fp64", "ozaki12", "ozaki14",
           "ozaki16", "ozaki18", "ozaki20", "gpu_compensated"]

for system, k in [("TPE", 2876), ("Oxazole", 526)]:
    sample = [r for r in rows if r["system"] == system]
    def norm(field):
        return hypot(*(float(r[field]) for r in sample))
    ref = norm("ref_norm")
    v = norm("absolute_product_norm")
    gamma = (k - 1) * u128 / (1 - (k - 1) * u128)
    rho = u / (1 - u) * ref + gamma * v
    lower = (norm("gpu_fp64_error") - rho) / (norm("ozaki18_error") + rho)
    print(system, len(sample), v / ref, u * v / ref, rho, lower)
    for method in methods:
        print(method, norm(method + "_error") / ref)

nz = [r for r in rows if float(r["ref_norm"]) > 0]
for method in methods:
    key = method + "_error"
    eta = [float(r[key]) / (u * float(r["absolute_product_norm"])) for r in nz]
    wins = sum(float(r[key]) < min(float(r["cpu_fp64_error"]),
                                   float(r["gpu_fp64_error"])) for r in nz)
    print(method, len(nz), min(eta), median(eta), max(eta), wins)
```

这里复核的是相同样本上的配对统计，CSV 只保存列范数等汇总量。对每个元素作正确舍入认证、改变点积次序或重新求解 SCF，均须取得原始矩阵或重新生成输入。

<a id="references"></a>

## 附录 B　数值方法文献索引

以下按研究问题排列。电子结构论文和软件资料已在第 3 节逐项链接，相关化学文献另见[量子化学数值精度综述](quantum_chemistry_precision.md)。

| 作者、年份与出处 | 文献与阅读位置 |
|---|---|
| Ogita, Rump & Oishi，2005，SIAM J. Sci. Comput. 26, 1955–1988 | [Accurate Sum and Dot Product](https://doi.org/10.1137/030601818)，第 5–6 节 |
| Ozaki, Ogita, Oishi & Rump，2012，Numer. Algorithms 59, 95–118 | [Error-free transformations of matrix multiplication by using fast routines of matrix multiplication and its applications](https://doi.org/10.1007/s11075-011-9478-1)，矩阵分块及无误差变换 |
| Jeannerod & Rump，2013，SIAM J. Matrix Anal. Appl. 34, 338–344 | [Improved Error Bounds for Inner Products in Floating-Point Arithmetic](https://doi.org/10.1137/120894488)，经典内积上界 |
| Higham & Mary，2020，SIAM J. Sci. Comput. 42, A3427–A3446 | [Sharper Probabilistic Backward Error Analysis for Basic Linear Algebra Kernels with Random Data](https://doi.org/10.1137/20M1314355)，第 3 节的点积后向误差与概率界 |
| Ootomo, Ozaki & Yokota，2024，Int. J. High Perform. Comput. Appl. 38, 297–313 | [DGEMM on Integer Matrix Multiplication Unit](https://doi.org/10.1177/10943420241239588)，图 7 |
| Ozaki, Uchino & Imamura，2025 年初稿，2026 年期刊版 | [Ozaki Scheme II](https://doi.org/10.1177/10943420261467787)，[作者版 v4](https://arxiv.org/html/2504.08009v4) 的算法和图 5 |
| Uchino, Ozaki & Imamura，SC Workshops 2025, 1824–1831 | [High-Performance and Power-Efficient Emulation of Matrix Multiplication Using INT8 Matrix Engines](https://doi.org/10.1145/3731599.3767539)，[图 3](https://arxiv.org/html/2508.03984v1) |
| Uchino, Ozaki & Imamura，2026，预印本 | [Error Analysis of Matrix Multiplication Emulation Using Ozaki-II Scheme](https://arxiv.org/abs/2602.02549)，定理 2、图 3–4 |
| Kawakami & Takahashi，2026，修订稿 | [Improved Scaling for Fast Mode of Ozaki Scheme II](https://arxiv.org/abs/2606.29129)，缩放公式与图 4 |
| Kouya，2026，预印本 | [Accelerating Multiple-Precision LU Decomposition with Ozaki Scheme II](https://arxiv.org/abs/2609.29554)，相消下的分段截断 |
| Rostovskis & Platonenko，2026，预印本 | [Emulating DGEMM and ZGEMM with INT8 Matrix Engines on Intel Arc GPUs](https://arxiv.org/html/2610.26945v1)，表 6–8、13 |
| Brower, Caday & Gunnels，2026，预印本 | [Providing Accuracy Guarantees for the Fixed-Point Emulation of Matrix Multiplication](https://arxiv.org/html/2611.19008v1)，第 2–3、5–6 节 |
| E. Zhang，2026，预印本 | [Accurate Products, Inaccurate Inverse](https://arxiv.org/abs/2611.31030)，图 1、表 II |
| Carson & Ma，2026，预印本 | [Adaptive accuracy-driven parameter selection for the Ozaki-II scheme and its application to block LU factorization](https://arxiv.org/pdf/2612.11504)，第 3 节 |
| H. Zhang，2026，预印本 | [Boosting FP64 Linear Algebra on Apple Silicon](https://arxiv.org/html/2612.18788v1)，第 4.2 节图 5 |
