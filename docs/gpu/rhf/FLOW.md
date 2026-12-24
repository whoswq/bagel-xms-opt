# 密度拟合 Hartree–Fock

## 闭壳层 DF-RHF

[run_bagel_](../../../src/run_bagel.cc) 读取分子和 `hf`。常规 CPU 入口为 [RHF](../../../src/scf/hf/rhf.cc)，可显式选用[补偿 DF](../../../src/scf/hf/compensated_df.h)。[RHFOptions](../../../src/scf/hf/cuda/job.cc) 检查单进程、球谐基、辅助基、初猜及后续消费者，决定几何构造时立即、延迟或并行准备主机 AO。磁场、周期性、重启等不支持的全局请求会报错。

1. [startup](../../../src/scf/hf/cuda/rhf_cuda.cc) 准备单电子矩阵，随后构造 [DF 后端](DF.md) 和原子初猜。重叠矩阵 $S$ 与核哈密顿量 $h$ 均为 $n\times n$，须来自同一几何。
2. 从占据系数 $C_o$ 构造 $D=2C_oC_o^T$，以 $F=h+J[D]-K[D]/2$ 构造 Fock。DIIS 使用非正交基残差 $FDS-SDF$。对角化求解 $FC=SC\varepsilon$，主要开销为 $O(n^3)$，历史存储与 DIIS 深度及 $n^2$ 成正比。
3. [驻留迭代](../../../src/scf/hf/cuda/resident.cu) 需要原子初猜和可用的流水线。设备保留轨道、密度与可容纳的历史，主机控制停止条件。普通路径可由主机对角化和更新。
4. 收敛后 `conv_to_ref` 保存能量、系数和占据数。相邻 [AVAS](../active_guess/FLOW.md) 可继续使用 Fock 和重叠矩阵。主机工作线程完成后才发布结果，异常时丢弃未完成的数据。设备 DF 的消费者由 [RHFJob](../../../src/scf/hf/cuda/job.cc) 预先识别。

## 开壳层 ROHF 与 UHF

[独立单点](../DEVELOPMENT.md#li3-开壳层单点)的输入包含两块，第一块为 `molecule`，第二块为 `rohf` 或 `uhf`。HF 以 `nopen` 指定 $N_\alpha-N_\beta$，缺省取电子数对 2 的余数。单进程、实数球谐 DF 和原子初猜下，[CudaOpenHF](../../../src/scf/hf/cuda/rhf_cuda.cc) 复用 RHF 的单电子积分、度量、白化及原子分数占据初猜。支持 GEMMul8 和 cuSOLVER 的构建沿用 RHF 的默认驻留条件。未接入重启、AVAS、后续多参考任务及导数。

1. [驻留求解器](../../../src/scf/hf/cuda/resident.cu) 在设备上正交化并求初猜轨道，按两套占据数形成 $D_\sigma=2C_\sigma C_\sigma^T$，总密度为 $D=(D_\alpha+D_\beta)/2$。UHF 保留初始正交化矩阵，ROHF 每步对 $-C_\alpha^T S D S C_\alpha$ 对角化得到自然轨道。
2. [DF 流水线](../../../src/df/cuda/pipeline.cuh) 每次只遍历一遍白化积分。每块计算一次 $J[D]$，两次交换共用半变换工作区和兼容的 Ozaki II 编码。设备组装 $F_\sigma=h+J[D]-K_\sigma$。空 β 占据跳过第二次交换。交换使用未缩放的占据列，原子初猜的分数占据交换乘以 $1/2$。
3. 用 FP64 合并 $F_\alpha D_\alpha+F_\beta D_\beta$，右乘 $S$ 再减去转置。两套 Fock 历史共用一个残差历史和一次 DIIS 求解，遵守 `diis_start` 和 `diis_size`。容量规划按每列三个矩阵计费。ROHF 在自然轨道基下平均双占和虚轨道之间的 Fock 块。cuSOLVER 对角化后，设备更新两套轨道和密度。
4. 主机读取每轮能量、残差和求解器状态。收敛后 GPU 计算自旋重叠、自然轨道与自旋一阶密度矩阵，主机接收结果并生成 BAGEL 参考态。达到迭代上限仍未收敛时，任务报错并拒绝返回参考态。

核对 `CUDA_OPEN_HF scf=device`、`CUDA_SCF_TRANSFERS`、`ROHF_RESULT` 或 `UHF_RESULT` 及 `CUDA_OPEN_REFERENCE`。其中 `jk_calls` 统计实际自旋收缩次数，排除初猜，包含快速档切换时的复核。`gpu.profile` 逐次输出 `CUDA_JK` 的 `rank` 和 `coulomb`，两套自旋共用的耗时只记录一次。设备内存不足时沿用 RHF 分块及映射历史策略。

非驻留时保留原有主机轨道更新和单卡原生 FP64 J/K，日志记录 `scf=host`。不支持的混合精度请求以 `GPU_FALLBACK` 标明。独立 `gpu.verify` 使用这条路径，`F_alpha`、`F_beta` 对照首轮同一输入的主机 Fock。普通 CPU 输入继续使用原有求解器。

独立 CPU 和 CUDA 构建已对照 Li₃ 双重态的三档驻留 ROHF 和 UHF（aug-cc-pVTZ、TZVPP-JKFIT），以及仓库的 CH/ROHF 和 OH/UHF 样例。闭壳层回归覆盖常规八例的单卡 RHF 收敛性，其中 `watertz` 和 `fulvene` 另与 CPU 核对能量。各项均通过，本次收录 [Li₃ 的 UHF 三档结果](../BENCHMARK.md#li3-的-df-uhf-单点)。

## 驻留 HF 的精度

[全局精度](../common/PRECISION.md)由 `gpu.precision` 指定。下表中的模数适用于支持 Ozaki II 的乘积。初猜阶段包括首次 Fock 构造和轨道更新。库仑收缩、对角化、密度构造、DIIS 和收敛判断保留 FP64。主机控制的 HF 迭代使用原生双精度。

| 模式 | DF 白化和初猜 | 初猜后迭代 | 最终收敛检查 |
| --- | --- | --- | --- |
| `fast`（默认） | 20 模与谱修正 | 14 模，末期切至 18 模 | 18 模 |
| `accurate` | 20 模与谱修正 | 18 模 | 18 模 |
| `fp64` | 原生 FP64 | 原生 FP64 | 原生 FP64 |

设输入指定的 HF 残差阈值为 $\tau$。[State::evaluate](../../../src/scf/hf/cuda/resident.cu) 在 `fast` 的残差 RMS 降至 $\max(100\tau,\sqrt{\epsilon_{\mathrm{FP64}}})$ 或以下时切换，能量或残差非有限也触发切换。切换时清除 DIIS 历史，以同一密度重新构造 18 模 Fock 和残差。只有复核或后续迭代满足原阈值才接受收敛，非有限的复核结果会报错。复核增加一次 Fock 计算，迭代编号保持不变。

`CUDA_SCF_PHASE` 记录各阶段的交换和轨道乘积模数。设备能力、矩阵规模、重叠矩阵秩或工作区不适合时，轨道乘积保留 FP64，记录 `orbital_moduli=0`。`CUDA_SCF_PRECISION` 给出初猜后的 `fast_evaluations`、`final_evaluations` 和 `final_moduli`，原生 FP64 的模数记为 0。
