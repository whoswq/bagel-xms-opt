# 自旋标量 Krylov 收缩与多态 Dyall 微扰

[英文稿 PDF](spin-scalar-dyall.pdf) · [独立 LaTeX 源码包](arxiv-source.tar.gz) · [正文入口](main.tex) · [中文理论](../../tools/gpu/research/nevpt2/invariant/THEORY.md) · [程序和原始结果](../../tools/gpu/research/nevpt2/invariant/README.md)

论文共 13 页，含 3 张图、5 张表和 19 条文献。正文分开检验参考态覆盖、收缩误差和微扰阶数。全部文件保存在本地，尚未投稿。

## 主要结果

- [表 1 和图 1](results.tex)涵盖十个小分子体系。原七体系的 34 个匹配点上，二阶、三阶、XMS-CASPT2 对 FCI 的能隙 MAE 为 2.232、1.457、2.303 mEh。逐点取绝对值再平均，取消三阶收缩改变能隙 0.0085 mEh，固定投影加入三阶项改变 1.036 mEh。保留漏态的水分子构型后，三阶的能隙 RMSE 高于 XMS。另有 12 个追加点，其中 11 个匹配。[逐点能量](../../tools/gpu/research/nevpt2/invariant/cubic/results/points.csv)与[分组统计](../../tools/gpu/research/nevpt2/invariant/cubic/results/metrics.csv)均保留。
- [表 2 和图 2](torsion.tex)比较乙烯刚性扭转。在 SA3-CAS(4,3)/STO-3G 七个角度上，三阶两态总能逐点比 XMS 准，能隙 MAE 则为 2.850 和 1.976 mEh。[90° 的 CAS(2,2) XMS 重启检查](../../tools/gpu/research/nevpt2/invariant/torsion/REFERENCE.md#归档和程序复核)仍超限。正文使用共同参考归档。
- [表 3 和图 3](intersection.tex)把纯二阶补入两套活性空间的双向检验。先求[全电子 FCI 交点](../../tools/gpu/research/nevpt2/invariant/torsion/ci/fci.xyz)，再分别求各方法的交点并在[六个预测结构上反算 FCI](../../tools/gpu/research/nevpt2/invariant/torsion/ci/summary.csv)。CAS(4,3) 的二阶、三阶和 XMS 角度偏差依次为 −1.411°、+0.065° 和 +1.251°。
- [表 4](doublezeta.tex)在相同切面比较 [cc-pVDZ 交点](../../tools/gpu/research/nevpt2/invariant/torsion/ccpvdz/README.md)。[两套全电子 MR-CISD](../../tools/gpu/research/nevpt2/invariant/torsion/ccpvdz/mrci/README.md)都支持两个 Dyall 预测角比 XMS 更接近简并，对二阶和三阶的排序有分歧。角度是单端锥化角。未得到 cc-pVDZ 全 CI 或全维最低能量交点。
- [表 5](cost.tex)给出 [12 组单线程 CPU 配对计时](../../tools/gpu/research/nevpt2/invariant/performance/scaling/README.md)。二阶新实现保持原解，三个 cc-pVDZ 交点耗时为 XMS 的 1.22–1.24 倍。三阶复用索引后每点仍需 4.23–4.68 秒，起算位置与二阶不同。

## 理论和实现

| 正文 | 对应实现与验证 |
|---|---|
| [共同分区](model.tex)与[投影](contraction.tex) | [有序指标与自旋求和](../../tools/gpu/research/nevpt2/invariant/scalar/DERIVATION.md) · [加速二阶](../../tools/gpu/research/nevpt2/invariant/accelerated.py) |
| [固定投影的酉变换](cubic.tex) | [三阶程序](../../tools/gpu/research/nevpt2/invariant/cubic/__init__.py) · [独立矩阵展开](../../tools/gpu/research/nevpt2/invariant/cubic/check.py) |
| [协变、光滑性和片段可加性](separation.tex)与[有限收缩误差](bounds.tex) | [低自旋反例](../../tools/gpu/research/nevpt2/invariant/audit/README.md) · [固定阻尼下的检验](../../tools/gpu/research/nevpt2/invariant/cubic/README.md) |
| [归一化一阶电子态的解析导数](response.tex) | [前向与伴随](../../tools/gpu/research/nevpt2/invariant/cubic/duality.py) · [H₃ 分支平面](../../tools/gpu/research/nevpt2/invariant/cubic/results/cone.json) · [闭环相位](../../tools/gpu/research/nevpt2/invariant/cubic/results/loops.json) |
| [薄 QR、存储与计算量](evaluation.tex) | [等价变换检验](../../tools/gpu/research/nevpt2/invariant/performance/scaling/check_compact.py) · [三阶稀疏核](../../tools/gpu/research/nevpt2/invariant/cubic/sparse.cc) |

## 复算和构建

以下命令从本目录运行。只核对已有数值需要 Python 3 和 NumPy。`--audit` 在临时目录重建各项报告并逐文件比较，同时核对[表格源文件](tables.tex)。它会明确报告已归档的刚性 90° XMS 跨运行差异。原始[刚性扫描验收](../../tools/gpu/research/nevpt2/invariant/torsion/validate.py)保留非零退出状态。`--check` 只核对正文表格与当前汇总数据。

```bash
python3 -B data/prepare.py --audit
```

重新生成表格和图另需 Matplotlib。`package.sh` 使用 TeX Live、latexmk、BibTeX 和 Poppler。先在新目录编译，再将源码包解到另一个空目录，禁用 shell escape，使用内附的 `main.bbl` 连续编译三次。两次构建的排版文本须逐字节相同。源码包只含独立编译所需材料。重算电子结构需要上表链接的研究程序及对应运行环境。

```bash
python3 -B data/prepare.py
python3 -B data/plot.py
bash package.sh "$(mktemp -d)/build"
```

旧版图表、附录和未引用文献的复现说明见[历史记录](../../tools/gpu/research/nevpt2/invariant/HISTORY.md#历史计算与旧图)。
