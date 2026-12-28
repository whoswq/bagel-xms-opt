# 密度拟合 Hartree–Fock

## 闭壳层 DF-RHF

[run_bagel_](../../../src/run_bagel.cc) 读取分子和 `hf`。常规 CPU 入口为 [RHF](../../../src/scf/hf/rhf.cc)，可显式选用[补偿 DF](../../../src/scf/hf/compensated_df.h)。[RHFOptions](../../../src/scf/hf/cuda/job.cc) 检查单进程、球谐基、辅助基、初猜及后续消费者，决定几何构造时立即、延迟或并行准备主机 AO。磁场、周期性、重启等不支持的全局请求会报错。

1. [startup](../../../src/scf/hf/cuda/rhf_cuda.cc) 准备单电子矩阵，随后构造 [DF 后端](DF.md) 和原子初猜。重叠矩阵 $S$ 与核哈密顿量 $h$ 均为 $n\times n$，须来自同一几何。
2. 从占据系数 $C_o$ 构造 $D=2C_oC_o^T$，以 $F=h+J[D]-K[D]/2$ 构造 Fock。DIIS 使用非正交基残差 $FDS-SDF$。对角化求解 $FC=SC\varepsilon$，主要开销为 $O(n^3)$，历史存储与 DIIS 深度及 $n^2$ 成正比。
3. [驻留迭代](../../../src/scf/hf/cuda/resident.cu) 需要原子初猜和可用的流水线。设备保留轨道、密度与可容纳的历史，主机控制停止条件。普通路径可由主机对角化和更新。
4. 收敛后 `conv_to_ref` 保存能量、系数和占据数。相邻 [AVAS](../active_guess/FLOW.md) 可继续使用 Fock 和重叠矩阵。主机工作线程完成后才发布结果，异常时丢弃未完成的数据。设备 DF 的消费者由 [RHFJob](../../../src/scf/hf/cuda/job.cc) 预先识别。

## 开壳层 ROHF 与 UHF

[独立单点](../DEVELOPMENT.md#li3-开壳层单点)的输入包含两块，第一块为 `molecule`，第二块为 `rohf` 或 `uhf`。HF 以 `nopen` 指定 $N_\alpha-N_\beta$，缺省取电子数对 2 的余数。单进程、实数球谐 DF 和原子初猜下，[CudaOpenHF](../../../src/scf/hf/cuda/rhf_cuda.cc) 复用 RHF 的单电子积分、度量、白化及原子分数占据初猜。支持 GEMMul8 和 cuSOLVER 的构建沿用 RHF 的默认驻留条件。UHF 限独立单点。两者均未接入 GPU 重启和导数。

双重态 ROHF 可接 [AVAS](../active_guess/FLOW.md)、二阶 CSF CASSCF 和可选的 SS-SR XMS-CASPT2。内嵌解析导数任务保留主机原始 AO 三中心积分，供 Z 方程和积分导数使用。仅在下一步需要选轨时导出收敛密度对应的 $(F_\alpha+F_\beta)/2$ 与 AO 重叠。GPU 在已有工作区内求平均。相邻参考态和微扰任务继续复用白化 DF。

1. [驻留求解器](../../../src/scf/hf/cuda/resident.cu) 在设备上正交化并求初猜轨道，按两套占据数形成 $D_\sigma=2C_\sigma C_\sigma^T$，总密度为 $D=(D_\alpha+D_\beta)/2$。UHF 保留初始正交化矩阵，ROHF 每步对 $-C_\alpha^T S D S C_\alpha$ 对角化得到自然轨道。
2. [DF 流水线](../../../src/df/cuda/pipeline.cuh) 每次只遍历一遍白化积分。每块计算一次 $J[D]$，两次交换共用半变换工作区和兼容的 Ozaki II 编码。设备组装 $F_\sigma=h+J[D]-K_\sigma$。空 β 占据跳过第二次交换。交换使用未缩放的占据列，原子初猜的分数占据交换乘以 $1/2$。
3. 先合并 $F_\alpha D_\alpha+F_\beta D_\beta$，右乘 $S$ 再减去转置。两套 Fock 历史共用一个残差历史和一次 DIIS 求解，遵守 `diis_start` 和 `diis_size`。容量规划按每列三个矩阵计费。ROHF 在自然轨道基下平均双占和虚轨道之间的 Fock 块。cuSOLVER 对角化后，设备更新两套轨道和密度。
4. 主机读取每轮能量、残差和求解器状态。收敛后 GPU 计算自旋重叠、自然轨道与自旋一阶密度矩阵，主机接收结果并生成 BAGEL 参考态。达到迭代上限仍未收敛时，任务报错并拒绝返回参考态。

核对 `CUDA_OPEN_HF scf=device`、`CUDA_SCF_TRANSFERS`、`ROHF_RESULT` 或 `UHF_RESULT` 及 `CUDA_OPEN_REFERENCE`。其中 `jk_calls` 统计实际自旋收缩次数，排除初猜，包含快速档切换时的复核。`gpu.profile` 逐次输出 `CUDA_JK` 的 `rank` 和 `coulomb`，两套自旋共用的耗时只记录一次。设备内存不足时沿用 RHF 分块及映射历史策略。

非驻留时保留原有主机轨道更新和单卡原生 FP64 J/K，日志记录 `scf=host`。不支持的混合精度请求以 `GPU_FALLBACK` 标明。独立 `gpu.verify` 使用这条路径，`F_alpha`、`F_beta` 对照首轮同一输入的主机 Fock。普通 CPU 输入继续使用原有求解器。

独立 CPU 和 CUDA 构建已对照 Li₃ 双重态的三档驻留 ROHF 和 UHF（aug-cc-pVTZ、TZVPP-JKFIT），以及仓库的 CH/ROHF 和 OH/UHF 样例。闭壳层回归覆盖常规八例的单卡 RHF 收敛性，其中 `watertz` 和 `fulvene` 另与 CPU 核对能量。各项均通过。采用原生 FP64 残差乘法的版本已收录 [Li₃ 的 UHF 三档结果](../BENCHMARK.md#li3-的-df-uhf-单点)。

## 驻留 HF 的精度

[全局精度](../common/PRECISION.md)由 `gpu.precision` 指定。下表中的模数适用于支持 Ozaki II 的乘积。初猜阶段包括首次 Fock 构造和轨道更新。库仑收缩、对角化、密度构造、残差反对称化、DIIS 历史内积与线性求解、外推和收敛判断保留 FP64。主机控制的 HF 迭代使用原生双精度。

| 模式 | DF 白化和初猜 | 交换和适用的轨道乘法 | 残差与 ROHF 自然轨道乘法 | 最终收敛检查 |
| --- | --- | --- | --- | --- |
| `fast`（默认） | 20 模与度量求精 | 14 模，末期切至 18 模 | 自适应 18 模或 FP64 | 18 模或 FP64 |
| `accurate` | 20 模与度量求精 | 18 模 | 自适应 18 模或 FP64 | 18 模或 FP64 |
| `fp64` | 原生 FP64 | 原生 FP64 | 原生 FP64 | 原生 FP64 |

[驻留求解器](../../../src/scf/hf/cuda/resident.cu) 只对以下乘法比较 18 模 Ozaki II 和原生 DGEMM。交换阶段从 14 模切换到 18 模时沿用已有选择。

- RHF 先计算 $SC_o$ 和 $FC_o$，再计算 $(FC_o)(SC_o)^T$，保持占据列分解。原生路径仍在 DF 流水线中计算残差。
- ROHF、UHF 依次计算 $F_\alpha D_\alpha$、累加 $F_\beta D_\beta$、右乘 $S$。空 β 占据省去第二次乘法。
- ROHF 自然轨道变换以 $A=C_\alpha^T S$ 构造 $AD$ 和 $-(AD)A^T$，对角化后再计算 $C_\alpha U$。这四次乘法共用求解器工作区。UHF 仅在导出参考态时构造自然轨道，沿用原有精度。

1. `fp64` 直接走原生路径。混合精度档要求计算能力至少为 7.5 且设备报告的单精度与双精度吞吐量比至少为 16。设乘法形状为 $(M,N,K)$，设备有 $s$ 个流式多处理器。仅当 $MNK\ge 65536\max(64,s)$，$M,N\le65535$ 且 $K\le65536$ 时才查询工作区。前一项用于排除难以抵消启动开销的小乘法。
2. 各次乘法串行复用求解器工作区。GEMMul8 暂存区与一个试算输出的总大小须同时满足可用显存和 DF 预算的 1% 上限。重叠矩阵降秩后，没有预留空间的矩形乘法使用原生 FP64。
3. 以 $(M,N,K)$、左右转置标志和是否累加区分乘法。每个候选形状首次出现时，用同一组实际输入分别预热两种实现，再用 CUDA 事件计时。累加时复制相同的初值。试算输出的复制与校验不计入乘法耗时，计入整程时间。
4. 设 $X$ 和 $Y$ 分别为 Ozaki II 和 DGEMM 的输出。只有结果有限、$\|X-Y\|_F/\max(1,\|X\|_F,\|Y\|_F)\le10^{-12}$ 且 Ozaki II 耗时低于 DGEMM 的 90% 时才采用 18 模。否则直接使用本次 DGEMM 结果。选择只在本次 SCF 内复用，不逐次扫描输入的指数范围。RHF 两种形状均走原生时，后续迭代由 DF 流水线并发计算 $SC_o$ 和库仑项。

设输入指定的 HF 残差阈值为 $\tau$。[State::evaluate](../../../src/scf/hf/cuda/resident.cu) 在 `fast` 的残差 RMS 降至 $\max(100\tau,\sqrt{\epsilon_{\mathrm{FP64}}})$ 或以下时切换，能量或残差非有限也触发切换。切换时清除 DIIS 历史，以同一密度重新构造 18 模 Fock，再按已选路径计算残差。只有复核或后续迭代满足原阈值才接受收敛，非有限的复核结果会报错。复核增加一次 Fock 计算，迭代编号保持不变。

`CUDA_SCF_PHASE` 记录各阶段的交换和轨道乘积模数。设备能力、矩阵规模、重叠矩阵秩或工作区不适合时，轨道乘积保留 FP64，记录 `orbital_moduli=0`。`CUDA_SCF_PRECISION` 给出初猜后的 `fast_evaluations`、`final_evaluations` 和 `final_moduli`，原生 FP64 的模数记为 0。

`CUDA_SCF_ROUTE` 逐个记录试算形状、两种耗时（微秒）、归一化误差和最终选择。`CUDA_SCF_PRECISION` 的 `product_probes` 记录试算形状数。`residual_moduli` 和 `natural_moduli` 为 18 表示该组至少一次采用 Ozaki II。分别查看 `residual_ozaki`、`residual_fp64`、`natural_ozaki` 和 `natural_fp64` 确定两组实际使用的次数。计数包含同密度复核，排除预热、额外试算和收敛后的参考态导出。
