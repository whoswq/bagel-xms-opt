# 自旋标量多态 NEVPT2 与本轮 XMS-CASPT2

[乙烯的 CPU 扩基、活性空间和三个交点](scaling/README.md)另测了按根薄 QR 的新实现。以下 H20 及早期 CPU 结果使用原有矩路径，复现旧 CPU 调度可传入 `compact=False`。

**本次在甲醛 SA2(8,8) 上把含积分变换的连续微扰降至 80.51 ms。** 同一张 H20 上，XMS-CASPT2 为 230.30 ms。两边重做参考态的整程中位数分别为 2.598 和 2.722 s。若每次都新启进程，分别为 4.533 和 4.428 s。单次小任务优先 CPU。重复调用时保留进程和库，适用于逐几何重新求解。

[本轮 XMS 构建](../xms/current/README.md)从工作树重编 755 个库源文件。构建时仓库为 `f9c3fd4`，最后修改 `src` 的提交为 `97f0dc4`。在同事更新论文后再次对比，`src` 没有变化。采用 BAGEL SMITH V2、SS-SR、0.2 $E_h$ 虚移、等权 SA2、全电子相关。新方法使用[自旋标量空间列](../scalar/DERIVATION.md)、固定 `balanced`、$s=100\,E_h^{-2}$ 和 $\eta=10^{-6}$。两套微扰模型的能量不应逐项相等。下文分别检验实现精度、收缩误差和方法差异。

## 单卡整程

![单卡微扰和整程五次重复的中位数与范围](timing.png)

[矢量图](timing.pdf)和[数表](timings.csv)由[计时审计](report.py)及[绘图程序](plot.py)生成。每个标记为首轮后五次中位数，误差棒为最小至最大值，纵轴为对数刻度。小于标记的误差棒可能不可见。

[BAGEL 驱动](batch.cc)调用[同进程参考与交接](../xms/current/bridge.cc)。每轮都从分子积分、RHF、等权 SA-CASSCF 开始，在主机上重新收敛。XMS 使用 CSF 和 GPU 选项。另一条路径直接借用同一套白化 MO 三指标积分和双根 CI，交给 [FP64 求解器](../accelerated.py)。没有中间归档或重算 CI，仍包含主机 MO 变换和所需设备传输。甲醛的双电子输入从完整四指标的 15.91 MiB 降至 2.05 MiB。实测仅代表这个研究接口，尚未将整个 CASSCF 迭代放到 GPU，也没有把所有中间量常驻显存。

[首轮后五次](chain.json)与[另一次三次连续调用](warm_repeat.json)都记录主机时间及同步。下表单位为 ms。微扰从 CASSCF 完成起算，含各自的积分变换。整程从构建分子开始，包含返回主机及同步。每列独立取中位数。

| 体系 | Dyall 微扰 | XMS 微扰 | Dyall 整程 | XMS 整程 | Dyall 一侧 CASSCF | XMS 一侧 CASSCF |
|---|---:|---:|---:|---:|---:|---:|
| LiH (2,2) | 25.81 | 5.11 | 77.55 | 59.11 | 18.09 | 19.87 |
| 水 (4,4) | 31.34 | 12.62 | 512.63 | 465.97 | 438.75 | 421.79 |
| 甲醛 (6,6) | 54.11 | 53.06 | 547.42 | 483.18 | 406.82 | 363.83 |
| 甲醛 (8,8) | 80.51 | 230.30 | 2597.53 | 2722.27 | 2454.84 | 2422.75 |

在 (6,6) 上两条微扰的重复范围重叠，CASSCF 时间有波动。(8,8) 的微扰用时比为 2.86，整程只缩短 4.6%。独立启动的差距如下。两边都经同一 Python 和 C++ 入口，计入启动、库加载、CUDA 初始化、求解与退出。用 [24 次独立进程](fresh.json)，每格三次中位数。JIT 磁盘缓存可复用。

| 体系 | 新进程 Dyall / s | 新进程 XMS / s | 单次进程内 Dyall 微扰 / s¹ | 单次进程内 XMS 微扰 / s¹ |
|---|---:|---:|---:|---:|
| LiH (2,2) | 1.679 | 1.494 | 0.816 | 0.529 |
| 水 (4,4) | 2.358 | 1.772 | 0.996 | 0.464 |
| 甲醛 (6,6) | 2.406 | 1.975 | 1.098 | 0.640 |
| 甲醛 (8,8) | 4.533 | 4.428 | 1.074 | 0.862 |

¹ 后两列取上述独立进程内部的微扰计时，已计入前两列。

主机为 Xeon Platinum 8575C，单张 H20-3e。整程两边均用 4 个 BAGEL、OpenMP 和 MKL 线程，OpenBLAS 为 1。Python 3.10.22，NumPy 1.26.4、SciPy 1.13.1、PySCF 2.15.1、CuPy 13.6.0。四例 XMS 的 Fock 与 K2ext 运行在 GPU。甲醛 (8,8) 的 RDM 和分母另走 GPU。四例振幅迭代全部由 CPU 执行，`gpu_steps=0`。两根的迭代数依次为 5/6、12/14、13/13、14/14。Dyall 的投影解用直接谱分解，没有对应振幅迭代。小矩阵条件估计、Cholesky 和谱分解留在 CPU。

## CPU 与单卡的选择

[单线程 CPU 同进程实测](../xms/current/END_TO_END.md)每轮从相同已收敛的 BAGEL 参考重新做 MO 变换和微扰。另在 H20 主机的一个线程上用[固定输入](balanced.json)交错运行两种 Dyall 后端，输入均已变换为 MO 四指标积分。两组范围不同，按各自的列比较。单位为 ms，均为五次连续调用中位数。

| 体系 | 本地 CPU 变换及 Dyall | 本地 CPU 变换及 XMS | H20 主机 CPU 求解 | 单卡 Dyall 求解 |
|---|---:|---:|---:|---:|
| LiH (2,2) | 5.81 | 2.19 | 11.48 | 23.94 |
| 水 (4,4) | 9.86 | 10.71 | 19.62 | 28.29 |
| 甲醛 (6,6) | 38.09 | 76.24 | 82.63 | 43.11 |
| 甲醛 (8,8) | 480.35 | 457.83 | 968.52 | 71.31 |

本地 i7-13700K 单线程[固定积分对照](local.json)中，独立 CPU 矩算法到优化实现，在甲醛 (6,6) 从 57.19 降到 34.40 ms，(8,8) 从 2154.51 降到 497.44 ms。LiH 从 5.67 升到 6.12 ms。小空间也可以直接用 `full`。变更收缩算法会改变势能面，沿一条路径应固定。仅数值等价的收缩次序和设备可按形状与内存改变。

### CASCI(10,10)

采用[本轮甲醛 (8,8) 轨道与扩展 CASCI](../xms/current/large/README.md)。模型有 63,504 个行列式，两个根。此例没有重新优化十轨道 CASSCF。对照[单卡 XMS](xms10.tsv)的 CSF 版本，首轮后 3 次中位为 0.7073 s，行列式版本 3.2859 s，同主机 CPU-CSF 为 1.2266 s。均用 4 个主机线程。两根各迭代 12 步，最大残差 $8.70\times10^{-11}$ 以下，设备用于部分阶段。与 XMS 比较时取更快的 CSF 路径。

| Dyall 的固定积分计算 | 求解中位 / s | 说明 |
|---|---:|---|
| [初始 CUDA](large_initial.json) | 1.0034 | 3 次，双自旋与同自旋项融合 |
| [加入自旋分解](large_reduced.json) | 0.7697 | 3 次，合并单重态参考的两槽矢量分量 |
| [加入同自旋连接表](large_gpu.json) | 0.6636 | 5 次，去掉超过双替换的行列式对 |
| [本地单线程 CPU](large_cpu.json) | 26.306 | 3 次，用作独立算子核对 |
| [本地单线程 CPU 加自旋分解](large_reduced_cpu.json) | 20.206 | 3 次，显式 `spin_reduce=True` |

另测[四指标 MO 变换](mo10.txt)为 0.01166 s。相加约 0.6753 s，与 XMS 0.7073 s 接近。此数为两次中位数之和，没有测量十轨道整程。Dyall 及 XMS 的能隙为 0.149126181 和 0.146073040 $E_h$。本例没有非收缩参照，无法从两者之差估计收缩误差。单卡 CuPy 池在求解后保留约 5.80 GiB，未测峰值。CPU 稀疏乘法仍明显落后于本机 XMS 的 CSF 路线。

## 准确性与收敛性

[汇总审计](audit.json)按[项目门限](../../../../../../docs/gpu/VALIDATION.md)逐项复算。固定输入由 [XMS 同次归档](../xms/current/README.md)导出，独立重建 CI。与整程直接交接 BAGEL CI 的试验分开。交接时要求已知等电子数单重态且 $\lVert C-C^T\rVert_F<10^{-10}$ 才恢复精确的 α、β 交换对称性。这里 $C$ 按自旋串重排。另有[原始 CI 对照](../xms/current/END_TO_END.md)。

- 四组 `balanced` 加十轨道测试共 10 个态能、5 个能隙，CPU 与 GPU 的最大差为 $5.69\times10^{-14}$ 和 $8.53\times10^{-14}\,E_h$。15 个模型矩阵、40 个类修正及 40 组诊断量全部通过，最大范数差 $1.03\times10^{-13}$，其中水、甲醛 (6,6) 和 (10,10) 的 `2h1p` 各有一次依靠绝对门限通过。四例 `extended` 的 8 个态能、4 个能隙和 76 组矩阵与诊断全部通过，其中两项依靠绝对门限。两种阶数在四个固定参考中均未触发 QR 回退。
- [设备性质验证](properties.json)覆盖 H₂ 零分母、复模型三指标积分、乙烯和苯交叉附近及两个 H₃ 片段。18 个态能、20 个能隙及 78 组矩阵与诊断全部通过，无绝对门限回退。额外的复旋转矩阵最大差 $1.31\times10^{-13}\,E_h$。耦合成单重和三重态的片段非加性均低于 $9\times10^{-15}\,E_h$。乙烯 `0h2p` 和 `2h0p` 改走同模型增广 QR。片段可加性需要[完整根对和一致边缘平均场](../scalar/DERIVATION.md)。
- 整程对照固定输入的 208 组双根谱含参考及微扰，最大态能差 $7.52\times10^{-12}\,E_h$。四例整程 RHF 残差低于 $10^{-11}$，SA-CASSCF 达到 $10^{-10}$，末次 CI 迭代残差不超过 $10^{-11}$。Dyall 额外计算的 CAS 投影残差与 BAGEL 的迭代停止量不同，整程连续测试最大为 $2.94\times10^{-10}\,E_h$。未逐步对齐 RHF 或 CASSCF 的迭代轨迹。
- [一个主机线程](xms_1t.tsv)、[四个主机线程](xms_4t.tsv)和[十轨道回放](xms10.tsv)的 XMS 最大态能或能隙差 $3.13\times10^{-13}\,E_h$，最大末步残差 $9.49\times10^{-11}$。独立核验 162 项，未发现失败，无绝对门限回退。另有[主机变换探针记录](mo.txt)。

### 同积分上的模型差异

| 体系 | XMS 能隙 / $E_h$ | 非收缩能隙 / $E_h$ | `balanced` 能隙 / $E_h$ | `balanced` 与非收缩之差 / μ$E_h$ | `extended` 与非收缩之差 / μ$E_h$ |
|---|---:|---:|---:|---:|---:|
| LiH (2,2) | 0.123910696 | 0.125627614 | 0.125627614 | <0.000002 | <0.000002 |
| 水 (4,4) | 0.302107019 | 0.309597290 | 0.309598233 | +0.943 | +0.957 |
| 甲醛 (6,6) | 0.149552071 | 0.155692751 | 0.155866006 | +173.255 | +10.899 |
| 甲醛 (8,8) | 0.147064584 | 0.152189202 | 0.152251808 | +62.606 | +7.240 |

甲醛的主要收缩误差来自 `1h0p`。按这一发现加入第二张全局阶数表 `extended`，只将该类从 3 阶提高到 6 阶。[单卡实测](extended.json)的 (6,6) 和 (8,8) 求解分别从 43.11、71.31 升至 45.77、73.49 ms。[单线程实测](local_extended.json)为 34.47、507.37 ms。水的能隙偏差略增。此表按已测误差设计，尚未独立标定。收缩误差超过 $10^{-9}\,E_h$ 时不能将收缩与非收缩视为数值等价。

![各自交叉点的正负方向微扰能隙](cuts.png)

[交叉点数据](../xms/intersections/README.md)在每种方法自己的两条主轴上取正负位移，零点分别定位。图中横坐标不是共同的绝对几何。两条斜率和位置偏移应分别比较。[绘图数表](cuts.csv)与[矢量图](cuts.pdf)可独立读取。沿交叉缝的最低能量优化尚未完成。

## 求解器的等价优化

[实际代码](../accelerated.py)不生成全部外部行列式。对每一类，先以公共标量 $c=\mathrm{tr}(A)/m$ 居中，记 $K=H_{\rm act}-cI$。对物理源或活性算符图像 $Q$，以 $Q_j=K^jQ$ 递推。由 $K^\dagger=K$ 得

$$
M_{2j}=Q_j^\dagger Q_j,\qquad M_{2j+1}=Q_j^\dagger Q_{j+1}.
$$

$2k$ 个矩只需 $k$ 次哈密顿量作用。若先用活性图像，按二项式引入行内保留的外部能量 $\delta_r$，再恢复右乘 $cI-\bar A$。若算符维度太大则先缩到实际的外部源，在递推内计入 $\delta_r$。根据算符数、轨道数和工作区，选择先缩活性或外部指标，或按源分块。所有路径都求同一 $B^\dagger\Lambda^j B$。小矩阵经对角均衡和 Cholesky 正交化，条件估计低于 $10^{-13}$ 或分解失败则重建同阶增广 QR。不会删根或降低阶数。

自旋串交换具有共同确定奇偶性时，只算一半的自旋反转对。若为对称串、$M_S=0$ 且 $\|S_+C\|_F<10^{-10}$，利用单重态的两槽约化。两个外部自旋只能耦合成标量或矢量，活性自旋须与其相同。令 $P_\pm X=(X\pm X^T)/2$ 只作用于 α、β 行列式串，取一组活性 $M_S=0$ 的源 $X$。其中 $P_+X$ 为单重态，$P_-X$ 为三重态的零磁分量。哈密顿量与交换对易，两个投影的交叉矩为零。用 $P_+X+\sqrt{3}P_-X$ 作源，Gram 矩恰好给出标量加三份等价的矢量矩。其余排列的权重由反转对及 $1/\sqrt{h!\,p!}$ 处理。这一步依赖单重态，未通过检查时显式保留所需自旋。`spin_reduce` 控制额外的两槽合并，默认在 GPU 上开启，CPU 可显式打开。

当 `1h1p` 活性算符数小于外部组合数时，两端还可只递推 $E^\alpha_{uv}C$ 与单位源。另一个自旋由串转置给出。设 $D=(ai|uv)$、$E=(av|ui)$，则同自旋源的标量系数为 $2D-E$，矢量系数为 $-E$，单位源只进入标量部分。相应矩的系数为 2 和 6，覆盖自旋配对及矢量简并。三槽类的直接、交换组合使用 $(D+E)/2$ 和 $\sqrt3(D-E)/2$。这些归约均另对照逐自旋矩程序。

CPU 对长算符表缓存稀疏映射结构，分子积分和 CI 数值随输入更新。[CUDA 核](../spin_action.cu)按右端宽度分配线程，一次计算异自旋 CSR、两个同自旋乘积与能量平移。超过双替换的同自旋行列式对按 Slater–Condon 规则精确排除。复数模型使用通用稀疏乘法。新路径保持 FP64，未将速度归因于 Ozaki 或混合精度。

## 复现

先按[本轮 XMS 步骤](../xms/current/README.md)配置 `work`，准备 `cases`、`bundle`、[CPU 同进程记录](../xms/current/END_TO_END.md)与[十轨道输入](../xms/current/large/README.md)。在 `invariant` 下运行。`build_batch.py` 需在保留本轮编译对象的构建机执行。单卡机器同时需要 `batch`、`bundle/package`、`cases` 的输入和 Python 代码。日志和结果应写到新目录。

```sh
out=$(mktemp -d)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B paired.py "$work/cases" --moments --full --repeat 5 --output "$out/local.json"
python -B paired.py "$work/cases" --moments --order extended --repeat 5 --output "$out/local_extended.json"
python -B performance/large_case.py "$work/extra/ci10/input.npz" --output "$out/large_cpu.json"
python -B performance/build_batch.py --build "$work" --cases "$work/cases" \
  --bundle "$work/bundle" --cuda "$CUDA_HOME" --runtime "$CUDA_RUNTIME" --out "$work/batch"
```

```sh
export CUDA_VISIBLE_DEVICES=0
pkg=$work/bundle/package
export LD_LIBRARY_PATH="$pkg/lib:$LD_LIBRARY_PATH"
export MKL_ENABLE_INSTRUCTIONS=AVX2 I_MPI_PIN=0 I_MPI_FABRICS=shm
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE OMP_MAX_ACTIVE_LEVELS=2 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0
export BAGEL_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python -B performance/chain.py --batch "$work/batch" --package "$pkg" --repeat 5 --out "$out/warm"
python -B performance/chain.py --batch "$work/batch" --package "$pkg" --fresh --repeat 3 --out "$out/cold"
python -B performance/large_case.py "$pkg/ci10/input.npz" --other "$out/large_cpu.json" \
  --device cuda --repeat 5 --output "$out/large_gpu.json"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B performance/large_case.py "$pkg/ci10/input.npz" --spin-reduce \
  --other "$out/large_gpu.json" --output "$out/large_reduced_cpu.json"
python -B paired.py "$work/cases" --devices cpu cuda --repeat 5 --output "$out/balanced.json"
python -B paired.py "$work/cases" --devices cpu cuda --repeat 5 --order extended --output "$out/extended.json"
python -B performance/properties.py --device cuda --output "$out/properties.json"
```

本机复测单线程大空间 CPU 时另绑定逻辑核 10。`chain.py` 为每个输出目录生成 `chain.json` 和逐次日志。`report.py` 从本目录随附的结果重算审计和汇总表，`plot.py` 从该表与交叉切片重画图，需要 Matplotlib。运行前确认保留旧记录。
