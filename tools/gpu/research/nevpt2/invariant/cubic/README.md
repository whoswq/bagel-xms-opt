# 自旋标量 Dyall 微扰的三阶扩展

**同一投影里加入外部行列式之间的相互作用，改善了多数测试的绝对能量和能隙。** 在原七个体系的 34 个匹配点上，二阶、三阶、XMS-CASPT2 相对全 CI 的能隙平均绝对误差（MAE）分别为 2.232、1.457、2.303 m$E_h$。在另三个体系的 11 个匹配点上分别为 6.203、4.668、6.306 m$E_h$。H₆ 和 NH₃ 的十个能隙在原 CAS(4,4) 下均以 XMS 更准，改用 CAS(6,6) 后全部以三阶更准。三阶原型在乙烯上仍明显慢于 BAGEL 的 XMS 求解器。

[论文及源码](../../../../../../papers/spin-scalar-dyall/README.md) · [推导](../../../../../../papers/spin-scalar-dyall/cubic.tex) · [能量与反向传播](__init__.py) · [逐点能量](results/points.csv) · [误差统计](results/metrics.csv) · [二阶基线](../README.md)

![按分子比较匹配点的态能和能隙平均绝对误差，浅色背景是新增三组扫描](../../../../../../papers/spin-scalar-dyall/figures/third.png)

[先以 FCI 定位的乙烯扭转锥化交点](../torsion/ci/fci.xyz)上，CAS(4,3) 二阶、三阶、XMS 的能隙为 5.075、0.210、4.406 mEh。三种方法在相同切面上的交点偏移分别为 −1.411°、+0.065°、+1.251°，[在各自预测结构上重算 FCI](../torsion/ci/summary.csv)得 4.455、0.206、3.964 mEh。这个基准限于 STO-3G，未在交叉缝上优化能量。

[乙烯刚性扭转的全电子 FCI](../torsion/README.md)给出另一项限制。CAS(2,2) 只在五个角度覆盖两目标态，五点三阶能隙都比 XMS 更准。事后换成七点都覆盖的 CAS(4,3)，三阶的两根总能仍逐点更准，能隙 MAE 则为 2.850 mEh，高于 XMS 的 1.976 mEh。

## 先跑一个例子

在 `tools/gpu/research/nevpt2/invariant` 下执行。小体系需要 Python、NumPy、SciPy 和 PySCF。下面使用 6-31G 水的同一份等权双根参考，先计算能量再求全部导数。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B - <<'PY'
from analytic import sa_refs, sacasscf
from cubic import Cubic

ref = sacasscf.prepare(sa_refs.reference('water'))
m = Cubic(ref.data)
print(m.second, m.third, m.heff, m.energies, sep='\n')
r = m.response(ref)
print(r['gradients'], r['numerator'][0,1], r['nac'][0,1], sep='\n')
print(r['info']['solves'])
PY
```

- `second` 含参考能。`third` 是三阶增量，`heff` 是两者之和，均在输入模型基下。`energies` 为最终态能，`states` 是 `rot` 指定的半正则轨道下、以 `masks` 排列的物理行列式系数。内部 `x` 和 `image` 是 CAS 本征基的外部生成元和相互作用结果。
- 默认 `order='balanced'` 使用[已有分阶表](../scalar/krylov.py)，`order=0` 计算非收缩对照。固定 $s=100\,E_h^{-2}$ 和 $\eta=10^{-6}$。应在整条路径上固定这些参数，改变 $s$ 会改变电子模型本身。
- `cubic.nuclear(mc)` 直接返回梯度、未除能隙的耦合分子和 NAC。能量单位 $E_h$，长度单位 bohr。默认 $|E_j-E_i|\le10^{-7}E_h$ 时，受影响的绝热梯度和对应 NAC 为 `NaN`，可用对称耦合分子矩阵做简并微扰。
- 目前限实数同自旋等权参考、完整正交轨道、无冻结核。上限沿用[解析原型](../analytic/README.md)的 63 个 MO、每个活性块 500 个行列式和 2500 个联立变量。需要四指标 MO 积分，也可以由 DF 因子还原。`max_mib` 是主要数组的预估门限，不能当作实际峰值。正式 BAGEL 的逐态 `nevpt2` 入口没有改变。

## 三阶项由哪一组振幅构造

[Sharma、Jeanmairet 和 Alavi](https://doi.org/10.1063/1.4939752)已经给出模型空间不变的 Dyall 准简并微扰框架。[Sokolov 综述的式 (20)](https://arxiv.org/html/2401.11262v1)列出非收缩三阶矩阵元。单态强收缩三阶已有 [Angeli 等的工作](https://doi.org/10.1063/1.2148946)，[Kempfer 等](https://doi.org/10.1021/acs.jctc.4c01735)也讨论了对一阶向量作用哈密顿量。相同形式的指数阻尼见 [Chiang 等的式 (26)](https://arxiv.org/html/2602.18590v1)。本实现关注有限正则化、增广收缩、物理回投和导数怎样一起定义。

记 $P$ 为选定的模型子空间，$Q$ 为可达外部行列式支撑。对每类保留一个外部空间轨道标签作列，所有自旋通道先求内积，再做共同的[增广 Krylov 投影](../scalar/DERIVATION.md)。堆叠列标签后用 $\mathcal L_c,B_c$ 表示投影能差算符和源，$F$ 表示去掉辅助分量、恢复有序槽并反对称化到物理行列式的映射。选择 $f_s(d)=(1-\exp(-s d^2))/d$，零处连续延拓为零。

$$ T_c=-f_s(\mathcal L_c) B_c,\qquad X=-F f_{s/2}(\mathcal L_c) B_c,\qquad V=Q(H-H_D)Q. $$

$$ H_{\rm eff}^{[3]}=H_{\rm eff}^{[2]}+K_3,\qquad K_3=X^\dagger V X. $$

在固定的投影空间里，用 $F^\dagger V F$ 作外部扰动，沿用[二阶模型内规范](../../../../../../papers/spin-scalar-dyall/cubic.tex)。由 $2f_{s/2}-d f_{s/2}^2=f_s$，生成元取半参数才能给出既定的二阶对角元。三阶的模型块只剩外部相互作用与一阶生成元的二重对易子。有限 $s$ 下仍有一阶残余耦合，额外的二阶非对角生成元可能改变结果。这是固定酉变换的一种延拓。不能将其等同于一般的高阶完全解耦，也不能将阻尼视为选择参考态的保证。

$X$ 随参考表象右乘同一个酉矩阵，物理旋转下与 $V$ 同步变换。对满足[片段定理](../../../../../../papers/spin-scalar-dyall/separation.tex)的完整局域根对和相容平均场，$X_{AB}=X_A\otimes\Phi_B+\Phi_A\otimes X_B$。利用 $\Phi^\dagger X=0$、$\Phi^\dagger V\Phi=0$ 与可加分区，得到三阶能量矩阵的可加性。结论限能量矩阵。当前程序测试实正交旋转。

若 $d_X$ 是相同 $s/2$ 下收缩与非收缩生成元之差的 Frobenius 范数上界，可在[有限阶界](../../../../../../papers/spin-scalar-dyall/bounds.tex)中把各类各列的界平方求和开方。展开差矩阵可得

$$ \|K_3^{\rm full}-K_3\|_2\le 2\|VX\|_2 d_X+\|V\|_2 d_X^2. $$

把它加到二阶界后再乘二可控制能隙的收缩误差。这里只比较同一个电子模型。下表直接用非收缩解复核。

## 能量、缺态和参数

全部对照都用同一几何的同一套拟合积分、等权参考和全电子相关。XMS 为 BAGEL SMITH V2 的 SS-SR 版本，虚移 $0.2\,E_h$。沿用[原始比较](../fci_set/README.md)的子空间匹配规则，最低两态的最小主权重至少 0.5，FCI 第三与第二单重态相距至少 $10^{-5} E_h$。该判据用到 FCI 向量，不能直接部署到轨迹中。原始 35 点用于方法开发。表内各行有重叠，单位为 m$E_h$，各格依次列二阶、三阶、XMS。

| 组别 | 点数 | 能隙 MAE | 能隙 RMSE | 三阶能隙优于 XMS |
|---|---:|---:|---:|---:|
| 原七体系匹配点 | 34 | 2.232 / 1.457 / 2.303 | 3.003 / 2.206 / 2.834 | 21 |
| 原七体系全部 | 35 | 5.529 / 5.345 / 5.939 | 20.106 / 23.349 / 22.076 | 21 |
| 事后跟踪水的轨道 | 35 | 2.825 / 1.864 / 2.380 | 4.885 / 3.434 / 2.918 | 21 |
| 四体系改用 STO-3G | 20 | 3.618 / 1.032 / 5.302 | 4.385 / 1.249 / 7.889 | 20 |
| 新增三体系匹配点 | 11 | 6.203 / 4.668 / 6.306 | 7.008 / 5.749 / 7.223 | 8 |
| 新增三体系全部 | 12 | 6.277 / 5.158 / 6.416 | 7.015 / 6.289 / 7.257 | 8 |

- 原始 34 个匹配点上，三阶的 S₀、S₁ 态能 MAE 为 6.083、6.590，XMS 为 12.636、11.778。三阶更接近 FCI 的态能有 64/68 个。原始缺态水的能隙误差却增至 137.533，XMS 为 129.554。H₂ 的[耦合零分母](results/check.json)处，第三单重态的三阶绝对误差仍达 171.834，扩至 CAS(2,3) 后为 3.552。
- [参数扫描](results/sensitivity.csv)沿用原来的三档 $s=25,100,400$ 和三档 XMS 虚移 $0.1,0.2,0.3\,E_h$。两侧参数独立定义。34 点的三阶能隙 MAE 为 1.541、1.457、1.446，XMS 为 2.373、2.303、2.204。固定默认参数逐次去掉一个体系，XMS 减三阶的 MAE 差在 0.368 至 1.244 之间。这些扫描点相互关联。
- [Li₂、BH₃ 和 LiH₂⁺](../fci_set/transfer/README.md)的 11 个匹配点上，三阶有 17/22 个态能更准。Li₂ 的能隙只赢了 1/4，BH₃ 为 4/4。LiH₂⁺ 在 1.5 Å 缺态。事后四点统一改用 [SA3-CAS(2,3)](results/expanded.json)，S₁−S₀ 能隙 MAE 为 5.199、1.270、4.382，S₂−S₁ 为 0.630、0.311、0.217。活性轨道和平均态数同时改变。
- 两组匹配点上，三阶收缩与非收缩的能隙最大差分别为 93.81 和 6.86 μ$E_h$ 以内。72 份双根输入上，独立全行列式算符对照的 $VX$ 最大范数差为 $5.86\times10^{-15}E_h$ 以内，`failed=0`、`abs_fallback=0`。收缩二阶谱与原记录的最大态能或能隙差低于 $3.56\times10^{-14}E_h$。

## 扩大活性空间

针对原表中三阶五次都未超过 XMS 的两组，固定十个几何、基组与拟合哈密顿量，改变前沿轨道数，重新优化等权双根参考。表中是相对同一哈密顿量 FCI 的能隙 MAE，单位为 m$E_h$。对原双根空间所作的扩展属于事后检验，均未并回原样本。

| 体系和基组 | CAS | 二阶 | 三阶 | XMS | 三阶较准的能隙 |
|---|---|---:|---:|---:|---:|
| H₆ / 6-31G | (4,4) | 1.833 | 2.472 | 1.008 | 0/5 |
| H₆ / 6-31G | (6,6) | 3.918 | 2.316 | 3.353 | 5/5 |
| NH₃ / STO-3G | (4,4) | 2.253 | 2.003 | 1.094 | 0/5 |
| NH₃ / STO-3G | (6,5) | 4.561 | 4.027 | 4.080 | 2/5 |
| NH₃ / STO-3G | (6,6) | 1.803 | 0.530 | 2.306 | 5/5 |

[扩大到六轨道](results/valence.json)后 H₆ 三阶误差只减小 0.156，排序逆转主要来自 XMS 的误差增大。原 XMS 仍优于扩大空间后的三阶。NH₃ 的三阶误差降低 1.473，且低于原 XMS。[五轨道过渡测试](results/valence65.json)中三种方法误差都较大。只改变活动轨道的数目就足以影响结论，不能把这些数据解释成随 CAS 扩大单调收敛的证据。

[首次运行](results/valence_initial.json)的五个 NH₃ 参考均失败。STO-3G 只有 8 个空间轨道，2 个闭壳轨道和 6 个活性轨道占满整个空间。BAGEL 向 BLAS 传入空块，并在末步对零维矩阵调用 DSYEV。[CPU 二阶轨道优化](../../../../../../src/multi/casscf/cassecond.cc)现在跳过虚轨道相关的梯度、预条件和 Hessian 运算，保留闭壳层与活性空间的旋转。[半正则化](../../../../../../src/multi/casscf/casscf.cc)只对非空块求谱。该修复仅在常规 CPU 能量计算上验证。

- 对 CAS(6,6) 的十个参考逐点重算 FCI，两根态能与能隙相对原结果的最大差小于 $1.10\times10^{-12} E_h$。最小主权重均超过 0.956，第三、第二单重态间隔均大于 $0.051 E_h$。
- RHF、轨道、CI 和 XMS 残差最大分别低于 $9.09\times10^{-12}$、$9.98\times10^{-11}$、$9.70\times10^{-12}$ 和 $8.17\times10^{-11}$。XMS 迭代 6 至 12 步。独立全行列式作用与三阶 $VX$ 的最大范数差小于 $8.29\times10^{-16} E_h$，无绝对门限回退。收缩与非收缩三阶能隙最多相差 22.26 μ$E_h$。
- [独立重建及回归](results/reference_check.json)将十组 CAS 向量嵌入完整行列式基，从一、二阶密度矩阵重建能量和轨道梯度。态能及能隙偏差低于 $2.58\times10^{-12} E_h$，非冗余轨道梯度范数低于 $6.32\times10^{-10} E_h$。原 35 点另重算 35 个 RHF 能量、70 个 CAS 态能及 35 个能隙、70 个 XMS 态能及 35 个能隙，所有记录差为零，无 MKL 报错。

## 导数和交叉

对实对称矩阵权重 $W$，三阶附加项向生成元回传 $2VXW$，向相互作用回传 $XWX^T$。后者通过一、二电子移除矩阵求标量与积分导数，无须形成完整外部密度矩阵或显式高阶 RDM。分别对 $s$ 和 $s/2$ 的谱函数与增广投影反向传播，合并后再解[轨道和 CI 联立伴随方程](../analytic/adjoint/README.md)。每个独立的分子矩阵元只解一次转置方程。耦合保留 $T_c(s)$ 回投后的正交归一态框架，使用三阶能量矩阵更新绝热混合。它给出指定近似态的解析导数，尚未包含完整的高阶外部波函数。

- [正向和伴随对照](results/duality.json)覆盖 LiH、DF LiH、水、简并 H₃ 和非拟合的三态乙烯，包括未收缩和有限阻尼参数测试。38 个梯度、28 个耦合分子、28 个 NAC 和 9 个简并块原子矢量均通过，首次四组、[重算](results/duality_repeat.json)五组梯度用绝对门限，两次最大 NAC 三分量差分别为 $3.69\times10^{-13}$ 和 $4.19\times10^{-13}$ bohr$^{-1}$ 以内，转置求解最大真残差 $3.50\times 10^{-16}$ 以内。
- [LiH 及 H₄](results/derivatives.json)各五个几何，取末氢沿 $z$ 的一个方向。三阶和 XMS 的双态梯度合并 MAE 为 0.930 和 1.484 m$E_h$/bohr，能隙导数为 0.882 和 2.395 m$E_h$/bohr，NAC 幅值为 0.01454 和 0.02630 bohr$^{-1}$。三阶较准的项数分别为 15/20、9/10、9/10。三阶相对独立精化位移外推的梯度与 NAC 最大差为 $1.03\times10^{-10}$、$4.26\times10^{-11}$ 以内，直接用 BAGEL 归档位移为 $1.17\times10^{-8}$、$1.82\times10^{-7}$ 以内，均为原子单位。[原 XMS 位移误差](../fci_set/derivatives/README.md)仍保留。
- [固定外场 H₃](results/cone.json)的交点距 FCI 从[二阶](../fci_set/branching/README.md)的 $9.99\times10^{-5}$ 减至 $4.23\times10^{-5}$ bohr，九维分支平面最大主角从 0.04469° 减至 0.00861°。在距 FCI 交点 $10^{-4}$ bohr 的相同几何上，三阶 NAC 矢量相对误差仍为 30.05%。以 FCI 交点为圆心，半径取 $(2,7,20)\times10^{-5}$ bohr，[两根几何相位](results/loops.json)以 $\pi$ 为单位均为 FCI 的 (1,1,1)、二阶的 (0,0,1) 和三阶的 (0,1,1)。16 点与 32 点相同。
- [乙烯 47 个几何](results/ethylene.json)沿用[既有二维切片](../xms/intersections/README.md)。每点 6-31G*、等权 SA3-CAS(2,2)。前三轮拟合后的残隙仍有 $1.19\times10^{-6} E_h$，再以 0.00005 rad 半宽拟合一轮，得到 $(0.01966894,0.15439715)$ rad，残隙 $2.66\times10^{-10} E_h$。主斜率 0.136525、0.204655 $E_h$/rad，八次轴向复算的最大相对偏差为 0.0214%。三阶交点距 XMS 交点 0.11885 rad，此处 XMS 能隙 15.396 m$E_h$，非收缩三阶能隙 4.922 μ$E_h$。没有该点的 FCI 或最低能量交叉点参照。
- 乙烯全部参考与中心参考的最小重叠奇异值超过 0.974，全部 S₂−S₁ 大于 0.167 $E_h$。RHF、轨道、CI、XMS 残差最大分别低于 $9.67\times10^{-12}$、$9.14\times10^{-11}$、$5.25\times10^{-16}$、$7.24\times10^{-11}$。重建 CAS 与归档态能及能隙最大差低于 $3.52\times10^{-11} E_h$。二阶 QR 对照加速实现最大差低于 $1.71\times10^{-13} E_h$。
- [乙烯解析分支平面](results/ethylene_plane.json)在二阶、三阶各自的交点，用 PySCF 独立收敛拟合参考。初次常规 CASSCF 在三阶交点未达到起始收敛设置，改为先用较宽的宏迭代门限再做 Newton 精化。最终轨道梯度范数小于 $9\times10^{-13}$，CAS 及微扰态能和能隙与 BAGEL 归档结果均相差不到 $7\times10^{-11} E_h$。18 维三阶主斜率为 0.237680 和 0.148596 $E_h$/bohr，解析投影到扭转和锥化角的两条斜率与独立拟合相对差不超过 $8\times10^{-6}$。实验室坐标下二阶、三阶平面的主角为 12.30° 和 5.98°，未质量加权或刚体对齐。两者位于不同几何。

## 外部作用与成本

[基础实现](interaction.py)删除一个电子或一对电子，以剩余自旋串为行，删除的轨道组为列，保留费米相位。同自旋取有序对与反对称积分，异自旋取直接积分。若剩余串有 $h$ 个闭壳空穴和 $p$ 个虚电子，回填时必须补上至少 $\max(0,h-2)$ 个闭壳电子，最多补 $2-p$ 个虚电子。先按这两个上限分组，再按内存拆块。

[稀疏实现](sparse.cc)进一步只计算一行实际含有的列 $I_r$ 之间的耦合。正向计算 $A_{I_r,I_r}X_{I_r}$，伴随回传同一子块的积分密度。只取结构性非零位置，不做振幅筛选。乙烯三态含 242456 个外部行列式，按每个根统计，未分组的矩阵乘积项为 $6.35\times10^{12}$，按容量分组后为 $2.75\times10^{10}$，只在实际列之间作用为 $8.79\times10^8$。这是运算量，时间见下表。

[计时驱动](cost.py)使用乙烯三阶交点归档，i7-13700K 固定核、单线程。首次求解后两方法交替调用三次，取各自中位数。三阶从 MO 积分和参考列起算，含二阶投影与物理态重建，复用行列式索引。XMS 每次用独立进程读同一个参考，表内为 Smith 构造与求解，包含自身的积分变换。两路都不含参考优化和进程启动，三阶还未计入约 0.020 秒的积分导出。计时单位为秒。

| 实现 | 首次三阶 | 首次建索引 | 复用后三阶 | 其中外部作用 | 同轮 XMS |
|---|---:|---:|---:|---:|---:|
| [稠密面板](results/cost.json) | 13.246 | 5.033 | 8.262 | 8.154 | 0.0218 |
| [稀疏行](results/sparse_cost.json) | 6.132 | 5.464 | 0.639 | 0.531 | 0.0211 |

同一三阶模型复用索引后加速 12.9 倍。首次建表和外部作用仍然很贵。跨几何可用 `Cubic(next_data, plan=m.plan, max_mib=6144)` 复用同设备、相同轨道分区及完全相同的行列式顺序。只有拓扑索引可复用，振幅和积分都要重算。[稀疏核核验](results/sparse_check.json)比较 72 份双根输入及另一个三态乙烯输入，再在四个小体系上核对完整解析响应。155 个态能、79 个能隙、219 个作用或矩阵、37 组原子三分量全部通过，`failed=0`、`abs_fallback=0`。最大态能或能隙差为 $5.69\times10^{-14}\,E_h$ 以内。

### 单卡外部作用

[同机稠密对照](results/device.json)在 Xeon Platinum 8575C 单线程与一张 H20-3e 上复用相同拓扑。只把 $VX$ 放到 GPU，计入积分块上传及作用结果回传，二阶投影和其他步骤仍在 CPU。每个实现先算一次，再交替执行三次取中位数。Python 3.10.22、NumPy 1.26.4、SciPy 1.13.1、PySCF 2.15.1、CuPy 13.6.0。乙烯使用[常规积分参考](../analytic/sa_refs.py)的 $(-0.018,-0.15)$ rad，与上表的拟合交点不同。下表单位为毫秒。

| 输入 | 稠密 CPU | 稠密单卡 | 其中 CPU 外部作用 | 其中单卡外部作用 |
|---|---:|---:|---:|---:|
| BeH₂ | 50.74 | 29.94 | 23.81 | 2.69 |
| CH₂ | 23.74 | 23.48 | 4.25 | 4.07 |
| 水 | 15.87 | 17.72 | 2.61 | 4.39 |
| H₄ | 29.02 | 26.28 | 6.01 | 4.38 |
| H₆ | 44.01 | 27.79 | 18.86 | 2.59 |
| LiH | 26.28 | 24.78 | 5.50 | 4.04 |
| NH₃ | 33.69 | 26.14 | 12.55 | 4.47 |
| 乙烯 | 17699.12 | 736.16 | 17376.12 | 413.77 |

乙烯首次单卡求解 7.497 秒，其中建索引 6.763 秒。八个体系的 17 个态能和 10 个能隙与同机稠密 CPU 结果一致，24 组作用、增量和有效哈密顿量的 Frobenius 差不超过 $8.84\times10^{-15} E_h$。两类检查均为 `failed=0` 和 `abs_fallback=0`。小体系存在上传、启动和回传开销，水在单卡上较慢。

**稀疏 CUDA 分支待实机验证。** 本轮稠密试验结束后，另一次单卡作业等待约 29 分钟仍未分配到设备，已撤回。稀疏 CUDA 核只在主机端串行执行了索引和求和公式，不能据此判断设备编译、并行正确性或速度。上表未与稀疏 CPU 或 XMS 进行跨机器比较。

## 复算和依赖

本次本机使用 Python 3.11.7、NumPy 1.26.4、SciPy 1.11.4、PySCF 2.15.1、GCC 11.4。运行目录为 `invariant`。只核对已保存数据可运行 `python -B cubic/validate_results.py`，只需 NumPy。重新求解时新输出路径应事先不存在。[投影与矩阵检验](check.py)及以下四个物理测试使用本地计算环境和仓库里的小型记录。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BAGEL_NUM_THREADS=1
out=$(mktemp -d)
python -B cubic/validate_results.py
python -B cubic/check.py "$out/check.json"
python -B cubic/duality.py "$out/duality.json"
python -B cubic/cone.py "$out/cone.json"
python -B cubic/loops.py "$out/loops.json"
python -B cubic/sensitivity.py
```

按[主表](../fci_set/README.md)、[方向导数](../fci_set/derivatives/README.md)和[新增三体系](../fci_set/transfer/README.md)的步骤生成归档。下列 `main` 指前两个步骤共用的输出总目录，`extra` 指三体系的输出总目录。BAGEL 复用[原有 CPU 构建](../xms/current/README.md)对应的 `97f0dc4`，没有重编其他正在开发的模块。

```bash
python -B cubic/panel.py "$main/cases" "$out/table" --supplemental "$main/supplemental" --transfer "$extra/cases"
python -B cubic/expanded.py "$extra/expanded" "$out/expanded.json"
python -B cubic/sensitivity.py --root "$main/cases" --out "$out/parameters.csv"
python -B cubic/response_check.py "$main/cases" "$out/response.json" --lih "$main/diff-LiH" --h4 "$main/diff-H4"
c++ -std=c++14 -O3 -fPIC -shared cubic/sparse.cc -o "$out/sparse.so"
python -B cubic/duality.py "$out/duality_all.json" --ethylene "$out/sparse.so"
python -B cubic/ethylene_plane.py "$out/sparse.so" "$out/plane.json"
python -B cubic/device.py "$main/cases" "$out/molecules" --prepare
python -B cubic/sparse_check.py "$out/sparse.so" "$main/cases" "$extra/cases" "$out/sparse.json" \
  --supplemental "$main/supplemental" --ethylene "$out/molecules/ethylene.npz"
```

编译后的 CPU 内核通过 `Cubic(data, sparse_library=path)` 或 `nuclear(mc, sparse_library=path)` 显式传入。省略库即用 NumPy 稠密面板。在一张可见设备上可用 `device='cuda'` 运行稠密面板，或用 `device='cuda-sparse'` 运行[稀疏 CUDA 核](pack.cu)。两者均依赖 CuPy。后者无需 CPU 动态库，下面的[设备对照](device.py)用它来计算同机稀疏 CPU 参考。

```bash
export CUDA_VISIBLE_DEVICES=0
python -B cubic/device.py "$out/molecules" "$out/device.json" --repeat 3
python -B cubic/device.py "$out/molecules" "$out/sparse_device.json" --repeat 3 --sparse-library "$out/sparse.so"
```

[六轨道测试](valence.py)和[原 35 点回归](reference_check.py)使用上述 CPU 构建，在独立目录重编并替换 `casscf.cc` 和 `cassecond.cc` 对应的两个目标文件，重新链接同一组其余目标文件和 `libbagel.so`。复算可从相同源码版本加这两个改动完整构建，将含 BAGEL 和 xms_probe 的目录指定为 `fixed`。五轨道对照使用修改前的 `work`。首轮失败记录无需重新生成。

```bash
python -B cubic/valence.py "$fixed" "$out/six"
python -B cubic/reference_check.py "$fixed" "$out/regression" --expanded "$out/six"
python -B cubic/valence.py "$work" "$out/five" --nh3-five
```

乙烯另按[交叉切片](../xms/intersections/README.md)准备 `work`、运行库、`BAGEL_SHARE` 及三态探针 `probe`。下列第 36 号点按零起算，是本次四轮寻根的最终点。若独立重算的轮数改变，请按收敛记录选择最终点。运行中断后可用 `--resume` 在同一设置下重用含 `point.json` 的完整几何目录。计时可将整条命令绑定到同一空闲核。

```bash
python -B cubic/ethylene_ci.py "$work" "$probe" "$out/ethylene"
python -B cubic/cost.py "$out/ethylene/point-36" "$probe" "$out/dense"
python -B cubic/cost.py "$out/ethylene/point-36" "$probe" "$out/sparse" --sparse-library "$out/sparse.so"
```
