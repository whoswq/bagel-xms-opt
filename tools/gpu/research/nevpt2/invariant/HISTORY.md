# 共享收缩与非收缩参照的早期试验

[返回多态方法入口](README.md)。本页保留旧版的输入、成本与反例。下列共享收缩不能保证低自旋解离时的可加性，相关比较不代表后来的自旋标量收缩。

## 非收缩参照与早期共享收缩

以下选项和早期计时使用 `dyall.solve`。低自旋开壳层解离应避开 `shared`，见[反例](audit/README.md)。

- [BAGEL 探针](xms/xms_probe.cc)从参考存档导出实空间轨道积分。`xms/benchmark.py` 在 PySCF 行列式顺序下独立重求双单重态 CI 并核验两根能量和能隙。`input.npz` 文件中的 `cas_energies` 是对照量，移除该项后即可调用 `solve(**inputs, contraction='shared')`。没有新增 BAGEL 输入关键字。
- `solve` 要求闭壳层、活性、虚轨道依次排列。`h` 是实对称一电子矩阵，`eri` 为化学家记号四指标积分或形状为 $(n_{\rm aux},n,n)$ 的实白化 MO 因子。`nclosed` 为相关闭壳层数，`nact` 为活性轨道数，`nelec` 为活性 α、β 电子数对，`enuc` 含核排斥能。`ci` 的每列是一态，α 串在外、β 串在内。所有闭壳层均参与相关计算。
- 默认 `contraction='full'`。`shared` 是独立的收缩近似。取 `s=100`、`eta=1e-4` 为本次研究设置。沿同一势能面固定参数、模型根数和算法。`device='cuda'` 启用 [FP64 双态融合归约](contract.cu)和[大块算符图像生成](images.cu)。`fused=False` 关闭前者。多于两态或复数模型使用通用收缩。
- `max_dim=2500` 保护每个活性电子数块。对已测试的共享版 CAS(8,8) 和 CAS(10,10) 分别显式设置 5000、65000。`tile_mib=64` 只估算每块外部收缩的中间量，不限制总显存。计算前需考虑积分、QR、活性图像和稀疏矩阵。GPU 路径遇到设备错误会报错，CPU 可单独指定。大空间请避免直接放宽 `full` 的维数保护。
- 返回输入基下的 `h0`、`delta`、`heff`、各激发类 `sectors`，按能量排序的 `energies` 和混合系数列 `vectors`。能量单位为 Eh。`residual` 是 CAS 子空间残差，达到 $10^{-7}$ Eh 时拒绝输入。诊断与解读见[分母说明](THEORY.md)。
- `contraction='polynomial', window=10., kernel_tol=1.e-12` 是 [H₃＋H₃](proof/recurrence.py) 的设置。窗口为能差半宽，单位 Eh。若行和界无法保证覆盖谱则拒绝，需为所有片段和几何统一选择更宽窗口。高阶递推在小问题上开销较高。
- `inspect_resonance=True` 返回 `resonance` 的 `norm`、`gram`、轨道权重和半正则轨道变换。`max_residual_norm` 是外部残余耦合范数的可选上限，与 CAS 子空间残差分开。[H₂ 脚本](proof/h2.py)展示整簇扩展及轨道跟踪。
- [`model.solve_spin`](model.py) 先检查 $S^2$ 封闭性，再按总自旋分块并提升到最高权。用于无自旋轨道耦合的独立总自旋分区。`model.separated` 可对已知的非相互作用片段恢复最小乘积空间，先对角化再选态。

## 物理验证

| 性质 | 检验与结果 |
|---|---|
| 旋转不变性 | 测试复酉混合、严格简并和非简并模型。CASCI(10,10) 随机实旋转后，[完整矩阵偏差](results/rotation_gpu.json)为 4.62×10⁻¹⁴ Eh，能隙变化 4.26×10⁻¹⁴ Eh |
| 大小一致性 | 对不相互作用的 LiH＋LiH 和 LiH＋水，取两根乘两根的完整四态乘积。先混合片段闭壳层和虚轨道，再做复酉模型旋转。两种方法在 [CPU](results/spectators_cpu.json) 与 [GPU](results/spectators_gpu.json) 上的六个两两能隙最大加和偏差为 7.11×10⁻¹⁴ Eh。也逐项比较了八个二阶矩阵 |
| 锥形交叉 | 等边 H₃ 和外加偏轴点电荷的 H₃ 均得到秩为 2 的局部锥。带电荷时，共享版中心距全 CI 为 9.99×10⁻⁵ bohr，SA-CASSCF 为 1.74×10⁻³ bohr。修正后主斜率偏差均小于 0.15%。在同一个小环上，两态的模型空间 Berry 相位与全 CI 均为 π，SA-CASSCF 均为零。环外均为零 |
| 入侵态 | 在 3 个 $s$ 和 7 个正负能差上逐点检验，含零和 ±10⁻¹² Eh。[非收缩](results/verify_cpu.json)与[共享收缩](results/verify_shared_cpu.json)分别符合解析值。精确共振时 `max_damped_fraction=0.1` 的拒绝测试通过。该阈值只用于测试 |
| 绝对精度 | [LiH 四电子、19 轨道全 CI](xms/results/lih_fci.json)给出的能隙误差为非收缩 −1.827 mEh、XMS −3.544 mEh。共享版与非收缩能隙相差不到 10⁻¹⁰ Eh。Dyall 两个总能量误差更大，此例能隙较准有误差抵消 |

带点电荷 H₃ 的共享版记录见 [CPU](results/h3_charge_shared_cpu.json) 和 [GPU](results/h3_charge_shared_gpu.json)，无点电荷结果见 [CPU](results/h3_shared_cpu.json) 和 [GPU](results/h3_shared_gpu.json)。两组非收缩 GPU 对照分别为[有电荷](results/h3_charge_gpu.json)和[无电荷](results/h3_gpu.json)。沿路径独立寻根，两个后端可能在略有差别的坐标取样。固定输入精度由下述独立比较给出。

![H₃ 在偏轴点电荷下的交叉位置与同一条闭合路径上的两态能隙](topology/h3_loop.png)

左图中，灰圈围住共享版与全 CI 的交叉点。右图画出同一组几何上的能隙。全 CI 与共享版在各自中心附近有相近的主斜率，但中心仍相差约 40% 的小环半径，因此两条能隙曲线有可见差异。

## 早期共享收缩的成本

以下保留原构建记录。最新的 XMS 和自旋标量算法详见[性能报告](performance/README.md)及[计时图](performance/timing.png)。

### 同机单线程对照 XMS-CASPT2

时间单位为毫秒。[四组数据](xms/results/shared.json)使用同一 i7-13700K 核、相同参考和积分。共享版求解为七个独立进程中位数，含变换时间是它与既有 MO 变换中位数之和。XMS 使用 BAGEL CPU SMITH SS-SR、V2 源项、0.2 Eh 虚位移、无冻结核，构建选项为 GCC 11.4 `-O1 -DNDEBUG`。双方排除公共 RHF、CASSCF、存档读写、独立复核和进程启动。最后一列给出收缩本身引入的能隙变化。

| SA2 参考 | 共享版求解 | 估计含 MO 变换 | XMS 含变换 | 估计比值 | 共享减非收缩能隙 / mEh |
|---|---:|---:|---:|---:|---:|
| LiH (2,2) | 6.62 | 7.74 | 2.93 | 2.64 | −0.000000022 |
| 水 (4,4) | 16.20 | 18.88 | 12.89 | 1.46 | +0.037 |
| 甲醛 (6,6) | 40.31 | 59.81 | 82.63 | 0.72 | +0.253 |
| 甲醛 (8,8) | 664.25 | 684.00 | 475.97 | 1.44 | +0.166 |

甲醛 (8,8) 的非收缩单次求解为 52.90 秒。共享版将最大外部本征问题从 4900 维减到 258 维，基态和第一激发态分别升高 0.641、0.807 mEh。共享版能隙为 0.152355 Eh，XMS 为 0.147065 Eh。两种微扰模型的差异须独立于实现误差解读。

### 单卡与同机 CPU

[共享版固定输入](results/device_shared.json)使用一张 H20-3e，CPU 和 GPU 进程均设四个主机线程。同一进程交替测量 5 次，在完成主机结果回读后停止计时。下表为连续求解中位数，单位为毫秒，排除 AO 到 MO 变换、首次初始化、参考生成与验证。

| 参考 | CPU | 单卡 | CPU / 单卡 |
|---|---:|---:|---:|
| LiH (2,2) cc-pVDZ | 5.79 | 28.00 | 0.21 |
| 水 (4,4) cc-pVDZ | 12.10 | 71.04 | 0.17 |
| 甲醛 (6,6) cc-pVDZ | 66.88 | 82.44 | 0.81 |
| 甲醛 (8,8) cc-pVDZ | 675.42 | 129.27 | 5.22 |
| 甲醛 (6,6) cc-pVTZ，三指标 | 136.57 | 98.54 | 1.39 |

第一例的首次设备调用为 0.824 秒，其他分子在同一进程中复用已初始化的库。CuPy 首次编译和缓存状态会影响启动耗时。小空间更适合 CPU。五例的两根能量和一个能隙在存储精度下均相同，八个扇区、各扇区诊断及三个完整模型矩阵的最大范数差为 2.67×10⁻¹⁵。`failed` 和 `abs_fallback` 均为零。[非收缩同机记录](results/device.json)另列。

参数扫描表明，小分母与收缩误差应分开排查。LiH 的 $s$ 从 100 降到 25，能隙变化 −0.0575 mEh。三ζ甲醛的 $\eta$ 从 10⁻⁴ 增至 10⁻³，能隙变化 +0.0165 mEh。这里只检查了所列算例。

### 扩展到固定轨道 CASCI(10,10)

甲醛 SA-CASSCF(10,10) 两次在限时内未收敛。采用 [SA-CASSCF(8,8) 轨道加一个闭壳层和一个虚轨道](xms/results/h2co10.json)，重新求解两态 CASCI。未使用两次未收敛的轨道。63,504 维模型行列式基对应最大 402 维的外部本征问题。

[同一 CPU 核的三次独立进程复测](xms/results/paired_large.json)中，计入 MO 变换的共享版中位用时为 20.136 秒，XMS 为 7.579 秒，耗时比 2.66。能隙分别为 0.149476 和 0.146073 Eh。尚无该空间的非收缩结果，不能用两者之差估计共享收缩的误差。

[单卡首次求解](results/large_gpu.json)为 2.924 秒，随后三次中位数为 1.830 秒。对照[本地单线程](results/large_cpu.json)的两个总能量和一个能隙，最大绝对偏差分别为 4.26×10⁻¹⁴ 和 1.42×10⁻¹⁴ Eh，三个模型矩阵、八个扇区及八组诊断全部通过，`failed` 和 `abs_fallback` 均为零。未测同卡 XMS-CASPT2。此处不能用 CPU 的 XMS 时间推算 GPU 端到端加速。

## 复现与限制

以下脚本从本目录运行。输出为新文件。`work` 指向按 [XMS 复现步骤](xms/README.md)构建的目录。H₃ 与独立行列式检查无需 BAGEL。

```bash
out=$(mktemp -d)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B verify.py --output "$out/full.json"
python -B verify_shared.py --output "$out/shared.json"
python -B topology/h3.py --contraction shared --output "$out/h3.json"
python -B topology/h3.py --contraction shared --perturbed --output "$out/h3_charge.json"
python -B spectators.py "$work/run" --output "$out/size.json"
python -B large.py "$work/ci10/input.npz" --output "$out/large_cpu.json"

export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python -B device_check.py "$work/run/lih/input.npz" "$work/run/water/input.npz" \
    "$work/run/h2co/input.npz" "$work/h2co8/input.npz" --df --contraction shared \
    --max-dim 5000 --output "$out/device.json"
python -B large.py "$work/ci10/input.npz" --device cuda --repeat 3 --rotate \
    --cpu "$out/large_cpu.json" --output "$out/large_gpu.json"
```

`verify.py`、`verify_shared.py`、`spectators.py` 和 `topology/h3.py` 均接受 `--device cuda`。前两者分别使用[独立全行列式哈密顿量](results/verify_gpu.json)及[稠密自旋块、显式增广 SVD](results/verify_shared_gpu.json)作为对照。加入大块位串核后[重测了 20 组算符图像](results/shared_images_gpu.json)。程序对每个参考使用代数对角化，没有单独的微扰振幅迭代。CAS 残差与 XMS 迭代次数另存于各自数据。验收采用[项目规范](../../../../../docs/gpu/VALIDATION.md)。

当前限定实空间轨道、无冻结核。大小一致性依赖完整根对和可分的分区。新接口从主机内存传入 BAGEL 参考。整个 CASSCF 到微扰的显存常驻、一般分子的最低能量交叉点优化和 CAS(12,12) 成本仍待核实。

## 历史计算与旧图

[早期分子验证和单卡记录](proof/README.md)、[旋转与解离推导](proof/DERIVATION.md)、[文献核查](audit/REFERENCES.md)、[H₃ 拓扑](topology/README.md)和 [XMS 对照](xms/README.md)保留研究过程。[乙烯与苯的两条切片](xms/intersections/README.md)以各自交点为坐标原点，和[以共同 FCI 结构为基准的计算](torsion/README.md)分开解释。`polynomial` 及早期 `shared` 用于复核历史数据。

旧稿的单独能隙、导数耦合、切片图和两份附录已退出正文。保留[四个旧生成程序和旧稿独用的参考文献](audit/previous-paper.tar.gz)及原始输入。需要核对旧稿时，在仓库根目录把它们展开到独立目录。

```bash
out=$(mktemp -d)
ln -s "$PWD/tools" "$out/tools"
article="$out/papers/spin-scalar-dyall"
mkdir -p "$article"
tar -xzf tools/gpu/research/nevpt2/invariant/audit/previous-paper.tar.gz -C "$article"
for f in prepare plot geometry_table slices; do
  python3 -B "$article/data/$f.py"
done
```

## 旧版二阶模型
本文给出非收缩模型与早期共享收缩。关于低自旋解离，见[自旋标量收缩证明](scalar/DERIVATION.md)。关于一阶外部振幅、轨道响应及简并处的方向导数，见[解析导数](analytic/README.md)。[性能报告](performance/README.md)另列 FP64 等价变换与收缩近似的误差。

[完整推导及误差界](proof/DERIVATION.md)从固定分区的酉变换推导有限参数下的二阶模型块，并给出自旋耦合、切比雪夫递推、模型态响应及交叉点的稳定性条件。文中共享收缩的乘积证明限定在固定局域磁分量。耦合成低自旋态后可加性可能失效，见[解离和分子验证](proof/README.md)。

[求解器](dyall.py)的 `full` 路径用完整活性空间响应作为数值参照。`shared` 用所有参考态共享的收缩向量和增广正交投影压缩外部空间。两条路径都保留二阶非对角元，构造厄米有效哈密顿量。有限参数下的公式是本原型采用的研究模型。

## 与已有方法的关系

[Sharma、Jeanmairet 和 Alavi](https://doi.org/10.1063/1.4939752) 已用规范 Van Vleck 微扰、Dyall 哈密顿量和矩阵乘积态实现了模型空间旋转不变的准简并 NEVPT。[Sokolov 等](https://doi.org/10.1063/1.4986975)发展了非收缩 NEVPT2 的时间传播实现。本程序直接使用活性空间谱或投影后的谱。

高激发态仍可能出现入侵态，[Hayashi 等](https://pubmed.ncbi.nlm.nih.gov/38752530/)在局域准简并 NEVPT2 研究中给出了例子。平滑阻尼和锥形交叉检验参考 [Park 的 SA-DSRG-MRPT2 工作](https://arxiv.org/abs/2111.07253)。[独立展开](proof/check.py)核对了本模型在有限参数下的二阶 BCH 项。完整 DSRG 相似变换、共享投影与其他收缩的等价性以及优先权均未确立。

## 模型空间和分母

令 $C$ 的 $m$ 列为正交的 CAS 波函数。投影 $P=CC^\dagger$ 须与 CAS 哈密顿量对易。列向量可以是不同本征态的复线性组合。用 $P/m$ 的密度构造同一个 Fock 算符，分别对闭壳层和虚轨道块半正则化。所有根共用完整活性双电子相互作用。

令 $A=C^\dagger H C$。对每个外部自旋轨道串 $\mu$，记 $B_\mu=Q_\mu H C$，$D_\mu=Q_\mu H_{\rm Dyall}Q_\mu$。激发以闭壳层空穴数和虚粒子数 $(h,p)$ 标记，各取 0、1、2，排除 $(0,0)$，共八类。未选入模型的纯 CAS 根与 $P$ 的耦合为零。程序先扣除 $A,D_\mu$ 中相同的芯能，最后加回一次。

$$
\delta_\mu=\sum_{v\in\mu}\epsilon_v-\sum_{i\in\mu}\epsilon_i,\qquad
D_\mu=H_{\rm act}^{(N_\alpha',N_\beta')}+\delta_\mu I,\qquad
{\cal L}_\mu(X)=D_\mu X-XA .
$$

采用全体系固定的 $s>0$，量纲为 $E_h^{-2}$。

$$
f_s(d)=\begin{cases}
(1-\exp(-s d^2))/d & d\ne 0,\\
0 & d=0,
\end{cases}
\quad T_\mu=-f_s({\cal L}_\mu)B_\mu,
\quad H_{\rm eff}=A+\tfrac12\sum_\mu(B_\mu^\dagger T_\mu+T_\mu^\dagger B_\mu).
$$

分别对角化 $D_\mu$ 的活性部分和 $A$，把 $f_s$ 作用于两组本征值之差，最后将各扇区变回输入基。非零能差下，`full` 在 $s\to\infty$ 回到非收缩准简并 Van Vleck 二阶式。逐根强收缩的能量一般与此不同。

### 入侵态与诊断

$f_s(d)=sd+O(d^3)$ 且 $|f_s(d)|\le\sqrt{s}$。后者由 $1-\exp(-x)\le\min(1,x)$ 得到。所以 $\|T\|_F\le\sqrt{s}\|B\|_F$。在小能差处用 `expm1`，零点取连续延拓。测试用 $s=100$，对应 $1/\sqrt{s}=0.1\,E_h$ 的能标。该选择没有经过普遍标定。

`diagnostics` 逐扇区给出 $\sum |B|^2$、$\sum |B|^2 e^{-sd^2}$、$\sum |T|^2$，求和在实际参与微扰的本征基上进行。`damped_fraction` 是全体扇区第二项之和除以第一项之和，总耦合为零时取零。`max_damped_fraction` 可使过强阻尼直接报错。全局指标可能掩盖个别小通道，需结合逐扇区量、`amplitude_norm` 和 $s$ 敏感性判断。

阻尼消除了数值极点。若外部构型实际参与简并，应将相应轨道或缺失根纳入模型并重新检查收敛。例如，真简并的耦合两能级有一阶劈裂，有限二阶修正不能独自恢复该劈裂。

## 共享收缩

按自旋排列把 $B_\mu$ 写成 $\sum_j v_{\mu j} O_j C$。$O_j$ 是正规序后的活性产生、湮灭算符串。闭壳层收缩的一体项已经包含在 $h_{\rm core}$ 中。每种外部自旋排列使用同一物理列矩阵 $Z$。列次序为算符在外、模型态在内。

| 外部类 $(h,p)$ | 物理列空间 |
|---|---|
| $(2,2)$ | 活性部分不变，标量贡献乘模型单位阵，直接求和 |
| $(1,0),(0,1)$ | 全部单费米子 $O_j C$，附加每个同类外部轨道的实际源 $B_\mu/(1\,E_h)$，保留三算符源的信息 |
| $(1,1)$，两自旋数不变 | 单位算符对应的 $C$ 精确保留。对其余列 $(I-P)O_jC$ 单独正交化 |
| 其他情况 | 所有匹配自旋的单、双费米子算符生成的 $O_j C$ |

用固定的无量纲参数 $\eta>0$，作薄 QR 分解。

$$
\begin{pmatrix} Z \\ \eta I\end{pmatrix}
=\begin{pmatrix}Y\\F\end{pmatrix} R,\qquad
Y^\dagger Y+F^\dagger F=I.
$$

左侧始终满列秩，无需显式求逆或按重叠本征值硬截断。把分母及耦合一同换成

$$
\widetilde D_\mu =
Y^\dagger H_{\rm act}Y + F^\dagger(I_{\rm op}\otimes A)F +\delta_\mu I,\qquad
\widetilde B_\mu = Y^\dagger B_\mu .
$$

守恒的 $(1,1)$ 类还要直和精确保留的 $A+\delta_\mu I$ 块及其源 $C^\dagger B_\mu$。两个 $A$ 均使用扣除芯能后的值。辅助块为每个算符保留一份 $A$，能随旁观片段正确移能。若用固定常数乘单位阵，下面的抵消一般失效。

本轮取 $\eta=10^{-4}$。它改变投影与谱。即使裸分母等于零，投影后的多个分母也可能留下非零总修正。单电子测试在 $s=1000$ 时得到 $5.32\times10^{-11}\,E_h$，与[二维解析化简](verify_shared.py)一致。$\eta\to0$ 只在秩稳定时趋向通常的子空间投影，收缩本身的误差仍然存在。

## 性质和边界

### 模型空间旋转

对于任意酉矩阵 $U$，令 $C'=CU$。投影和态平均 Fock 不变，$A'=U^\dagger AU$，$B_\mu'=B_\mu U$，故 ${\cal L}'_\mu(XU)={\cal L}_\mu(X)U$。同一关系适用于整个函数 $f_s$，包括严格简并。

共享列同时右乘 $I_{\rm op}\otimes U$。在增广空间下半部施加对应的基变换，QR 得到的两组正交基只相差酉变换。辅助哈密顿量也作相应共轭变换。投影结果与 QR 的符号无关。两条路径均满足

$$ H_{\rm eff}(CU)=U^\dagger H_{\rm eff}(C) U . $$

矩阵按基变换协变，能量和所有能隙不变。改变模型投影、删根或单独改变某根的权重不在该结论内。

### 大小一致性

设 $H=H_L\otimes I+I\otimes H_R$，两片段无相互作用，参考轨道和活性划分可分，取完整乘积模型 $P_L\otimes P_R$、等权乘积密度和相同的 $s,\eta$。在片段局域表象中，一次 $H$ 只能使一个片段进入外部空间，两种源正交。左片段激发时，右片段保持在模型空间内。

$$ {\cal L}_{LR}(X_L\otimes I_R)=(D_L X_L-X_L A_L)\otimes I_R . $$

共享收缩中，带净电荷或自旋转移的其他列位于不同的片段粒子数块。中性激发先扣除乘积模型分量，左侧局域剩余列与右侧局域剩余列正交。单外部指标的源也是局域的。相关列适当排列后为 $Z_L\otimes C_R$，Gram 矩阵为 $Z_L^\dagger Z_L\otimes I_R$。投影的物理部分和辅助部分中，旁观能量的系数之和为 $Y^\dagger Y+F^\dagger F=I$。右片段能量仍严格抵消。交换两片段并相加，得到

$$ H_{\rm eff}^{LR}=H_{\rm eff}^L\otimes I_R+I_L\otimes H_{\rm eff}^R . $$

整个乘积模型再做任意酉混合时，上式相应共轭变换。若只截取超分子的最低几根而漏掉乘积态，或各片段自行改变活性空间和参数，该证明不再适用。[分子检验](spectators.py)采用分块直和的积分，排除了有限距离残余相互作用。

### 锥形交叉

对于可选实基、无自旋轨道耦合的同自旋双态，若轨道、模型投影及哈密顿量随几何光滑，且双态与第三态隔离，则在光滑局域基中有

$$ E_+-E_-=\sqrt{(H_{11}-H_{22})^2+4H_{12}^2}. $$

交叉需要 $H_{11}-H_{22}=0$ 和 $2H_{12}=0$ 同时成立。两分量对核坐标的雅可比秩为 2 时才有局部双锥。在小环上一次绕行对应两条实绝热态分别变号。协变性排除了选择模型基带来的伪跳变。交叉是否存在、在哪里、斜率如何仍需数值检查。CASSCF 根翻转或轨道解切换可能破坏前提。

[H₃ 测试](topology/README.md)独立定位交叉点，检验两个主斜率、径向线性、绕数和环内外 Berry 符号。所测的是混合后模型空间波函数的相位，未构造完整外部一阶波函数、解析梯度或导数耦合。

## 计算量

固定自旋的行列式维数为 $d=\binom{a}{N_\alpha}\binom{a}{N_\beta}$。`full` 对各所需电子数块支付 $O(d^3)$ 的稠密对角化成本。`shared` 对每个自旋通道以 $k$ 列的矩阵作用活性哈密顿量，随后计算 $O(dk^2+k^3)$ 的投影与小矩阵对角化。$(1,1)$ 类有 $k\le 2ma^2+m$，单外部指标类有 $k=m(a+n_{\rm ext})$。很小时 $k$ 可能大于 $d$。

同自旋项分别作用在两个字符串方向。异自旋库仑项以 CSR 保存，行非零位置数至多为 $\prod_\sigma [1+N_\sigma(a-N_\sigma)]$。单卡可直接由占据位串生成大块算符图像。外部积分只构造 $(n_{\rm MO}(n_{\rm closed}+a))^2$ 个元素，外部轨道组合再按工作区分块。仍有行列式数的组合增长、大的源矩阵和辅助列数随虚轨道增长的问题。没有证明任意体系的成本可由 XMS-CASPT2 乘常数界定。
