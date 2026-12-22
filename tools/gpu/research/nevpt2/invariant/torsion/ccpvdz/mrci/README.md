# 用全电子 MR-CISD 核对乙烯的 cc-pVDZ 交点

[三个候选结构和坐标](../README.md) · [交点对照](comparison.csv) · [有符号能差](signed.csv) · [各次扫描的能量和权重](energies.json) · [数值核验](checks.json)

**对这条受限切面，两套 MR-CISD 参照都支持新 Dyall 方法预测的交点比 XMS-CASPT2 更接近简并。** 纯二阶和含三阶项的结果各有优势，二者的排序随参照而变。三种候选方法都使用同一组等权 SA3-CAS(4,3) 参考。表中各列固定核坐标，列标题是预测该结构的方法。各行显示在这三个结构上用同一参照重算的 $S_1-S_0$ 能隙，单位为 eV。数值越小，结构在这一参照下越接近简并。

| 参照 | [XMS 88.86153°](../xms43.xyz) | [二阶 84.91891°](../second43.xyz) | [三阶 83.82195°](../cubic43.xyz) | 插值零点 / ° |
|---|---:|---:|---:|---:|
| MR-CISD，共同 SA3(4,3) 轨道 | 0.28289 | 0.04285 | **0.02302** | 84.21 |
| MR-CISD，逐态优化 (2,2) 轨道 | 0.25494 | **0.01185** | 0.05481 | 84.72 |
| 逐态 MR-CISD 加 $Q$ | 0.30635 | 0.06880 | **0.00360** | 83.76 |
| 逐态 MR-CISD 加 $Q/w$ | 0.31546 | 0.07905 | **0.01416** | 83.58 |

![同一切面上的两个单重态的有符号能差，三根竖线标出候选结构](splittings.png)

横坐标 $\alpha$ 是单端 H–C–H 角平分线与向外 C–C 轴的夹角。两端 H–H 向量正交，附加扭转角为零。沿[镜面对称线](../../README.md#全电子-fci-交点)分别求最低的偶、奇单重态，追踪 $\Delta=E({}^1A')-E({}^1A'')$。图中空心点为实算值。两条未校正曲线在 84.00° 和 84.91891° 之间均变号。表中零点取相邻异号值线性插值，未在这些插值点独立寻根。即使不做插值，这个区间内任一点离两个 Dyall 预测角都不到 1.10°，离 XMS 预测角至少 3.94°。

**范围**限于乙烯一个固定键长、固定 H–C–H 角的扭转锥化切面。两种 MR-CISD 计算都截断了参考空间以外的激发。结果可以比较交点位置，不能给出全 CI 误差界，也未确定全维最低能量交叉点或非绝热耦合的精度。[Barbatti 等](https://pubmed.ncbi.nlm.nih.gov/15634126/)曾用 MR-CISD 研究乙烯交叉缝及参考空间的影响。这里全部数值来自本项目同一拟合哈密顿量的计算。

## 参照与敏感性

1. 从 BAGEL 的 SA3 归档导出 16 电子、48 轨道的 cc-pVDZ 积分，沿用 cc-pVDZ-JKFIT，保留两个碳 1s 的相关。用单电子积分的两个连通块标记 33 个偶轨道及 15 个奇轨道。按四指标选择规则核验后置零禁戒元，六点删去的一、二电子积分块最大 Frobenius 范数分别低于 $6.22\times10^{-10}$ 和 $6.54\times10^{-10}\,E_h$。由 CAS 行列式占据核验两态奇偶性。读回 FCIDUMP 后逐项核对核排斥常数、单电子矩阵和完整双电子张量。
2. 使用 [block2](https://block2.readthedocs.io/en/latest/user/keywords.html) 0.5.4 的自旋适配 `mrcisd` 和 `big_site drt`。活性空间内保留完整组态，双占区至多两个空穴，外部区至多两个电子。先使用原有 6 个双占、3 个活性、39 个外部轨道。第二组在相同积分上使用 PySCF 2.15.1 分开优化偶、奇单重态的 CAS(2,2) 轨道，再以 7、2、39 分区求解。初猜选共同参考中开壳层主组态的第 7 和第 9 轨道。逐态优化同时改变了轨道和组态空间，不能把差别完全归给其中一项。
3. 以两端占据数投影得到完整 CAS 的权重 $w=\Vert P_{\rm CAS}\Psi_{\rm MRCI}\Vert^2$，并核验全态范数。对同一对称性的参考能定义 $Q=(1-w)(E_{\rm MRCI}-E_{\rm CAS})$。分别测试加 $Q$ 和加 $Q/w$ 两种 Davidson 型修正。权重和参考能的选择会影响这类[多参考高阶校正](https://www.molpro.net/manual/doku.php?id=the_mrci_program)，这里将它们作为敏感性检查。共同轨道的偶、奇态权重约为 0.862、0.887，逐态优化后约为 0.898、0.903。共同轨道上加 $Q$ 或 $Q/w$ 后，在 81° 至 88.86153° 内未见变号，故[完整表](comparison.csv)留空对应的插值角度。共同轨道加 $Q$ 在三个候选点给出 0.503、0.276、0.213 eV，不能只选校正后最接近简并的一组。
4. 另做一项辅助估计。用闭壳层 CCSD(T) 处理偶单重态，用 UCCSD(T) 处理奇三重态，再从同一套奇单重态优化轨道上的 MR-CISD 得到单重与三重的能量差。采用
   $$\Delta_{\rm aux}=E_{\rm CCSD(T)}({}^1A')-E_{\rm UCCSD(T)}({}^3A'')-[E_{\rm MRCI}({}^1A'')-E_{\rm MRCI}({}^3A'')].$$
   三个结构上的绝对值为 0.394、0.161 和 0.097 eV。奇单重态仍借用了 MR-CISD 的自旋劈裂，不能作为独立的双单重态 CCSD(T) 基准。以上所有校正均共享部分波函数或能量，不可作为独立样本投票。

## 求解精度

三个候选点的单重态结果取目标键维数 1200，81°、84°、86° 和辅助三重态用 600。下表核对同一截断模型的态能和有符号能差，终值门限为 $10^{-9}\,E_h$。各组均未使用绝对门限回退。改变键维数时同时收紧 Davidson 求解和扫描停止条件。

| 轨道与键维数 | 态能超限 | 能差超限 | 最大能差变化 / $E_h$ |
|---|---:|---:|---:|
| 共同，600 到 1200 | 3/6 | 3/3 | $3.27\times10^{-9}$ |
| 共同，1200 到 1800 | 0/6 | 0/3 | $1.91\times10^{-12}$ |
| 逐态，600 到 1200 | 0/6 | 0/3 | $1.57\times10^{-11}$ |

早期七次扫描在共同参考上未收敛，从 400 续算到 600 后仍可与直接升至 600 的结果相差约 $4\times10^{-7}\,E_h$。表中采用重新开始的统一设置。另从相同积分在空目录[复算 84°](repeat.json)，七个总能及七种能差的最大差均小于 $1.71\times10^{-13}\,E_h$。单线程 CPU 运行，收敛历程、耗时及截断权重保留在原始记录中。计算精度与 MR-CISD 模型的截断误差需要区分。

[不限制外部激发数的 DMRG 试算](dmrg_trials.json)在 86° 上使用相同积分，按镜面对称性分开计算单重态。原轨道顺序的最大键维数为 320，Fiedler 排序为 300，最后一次奇态能量仍改变 0.70 和 17.77 m$E_h$。这两组未收敛，未用于排序。

## 复算入口

在 `invariant/` 下执行。[离线程序](../../dz_mr_report.py)只需 NumPy，绘图另需 Matplotlib。

```bash
data=torsion/ccpvdz/mrci
out=$(mktemp -d)
python -B torsion/dz_mr_report.py "$data/energies.json" "$out" --plot
for f in comparison.csv signed.csv checks.json; do cmp "$data/$f" "$out/$f"; done
```

[电子结构计算](../../dz_mr.py)需要 PySCF 和 block2。`dst` 为[上一级复算](../README.md#复算)生成的目录，含 `43-path`。也可以从已编译的程序和相同的 `args` 数组重新产生六个构型的归档。使用独立空目录，避免覆盖其他实验。

```bash
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BAGEL_NUM_THREADS=1
archives=$(mktemp -d)
python -B torsion/dz_points.py "${args[@]}" --work "$archives" --model 43 \
  81 83.82195070504 84 84.91891158705 86 88.86152783894
jobs=$(mktemp -d)
for k in a c b s m x; do
  python -B torsion/dz_mr.py "$archives" "$jobs" --run "$k"
done
python -B torsion/dz_mr.py "$archives" "$jobs" --collect "$jobs/energies.json"
python -B torsion/dz_mr_report.py "$jobs/energies.json" "$jobs/results"
```
