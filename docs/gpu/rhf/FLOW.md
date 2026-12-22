# 闭壳层 DF-RHF

[run_bagel_](../../../src/run_bagel.cc) 读取分子和 `hf`。常规 CPU 入口为 [RHF](../../../src/scf/hf/rhf.cc)，可显式选用[补偿 DF](../../../src/scf/hf/compensated_df.h)。[RHFOptions](../../../src/scf/hf/cuda/job.cc) 检查单进程、球谐基、辅助基、初猜及后续消费者，决定几何构造时立即、延迟或并行准备主机 AO。磁场、周期性、重启等不支持的全局请求会报错。

1. [CudaRHF::startup](../../../src/scf/hf/cuda/rhf_cuda.cc) 准备单电子矩阵，随后构造 [DF 后端](DF.md) 和原子初猜。重叠矩阵 $S$ 与核哈密顿量 $h$ 均为 $n\times n$，须来自同一几何。
2. 从占据系数 $C_o$ 构造 $D=2C_oC_o^T$，以 $F=h+J[D]-K[D]/2$ 构造 Fock。DIIS 使用非正交基残差 $FDS-SDF$。对角化求解 $FC=SC\varepsilon$，主要开销为 $O(n^3)$，历史存储与 DIIS 深度及 $n^2$ 成正比。
3. [驻留迭代](../../../src/scf/hf/cuda/resident.cu) 需要原子初猜和可用的流水线。设备保留轨道、密度与可容纳的历史，主机控制停止条件。普通路径可由主机对角化和更新。
4. 收敛后 `conv_to_ref` 保存能量、系数和占据数。相邻 [AVAS](../active_guess/FLOW.md) 可继续使用 Fock 和重叠矩阵。主机工作线程完成后才发布结果，异常时丢弃未完成的数据。设备 DF 的消费者由 [RHFJob](../../../src/scf/hf/cuda/job.cc) 预先识别。

## 驻留 RHF 的精度

[全局精度](../common/PRECISION.md)由 `gpu.precision` 指定。下表中的模数适用于支持 Ozaki II 的乘积。初猜阶段包括首次 Fock 构造和轨道更新。库仑收缩、对角化、密度构造、DIIS 和收敛判断保留 FP64。主机控制的 RHF 迭代使用原生双精度。

| 模式 | DF 白化和初猜 | 初猜后迭代 | 最终收敛检查 |
| --- | --- | --- | --- |
| `fast`（默认） | 20 模与谱修正 | 14 模，末期切至 18 模 | 18 模 |
| `accurate` | 20 模与谱修正 | 18 模 | 18 模 |
| `fp64` | 原生 FP64 | 原生 FP64 | 原生 FP64 |

设输入指定的 RHF 残差阈值为 $\tau$。[State::evaluate](../../../src/scf/hf/cuda/resident.cu) 在 `fast` 的残差 RMS 降至 $\max(100\tau,\sqrt{\epsilon_{\mathrm{FP64}}})$ 或以下时切换，能量或残差非有限也触发切换。切换时清除 DIIS 历史，以同一密度重新构造 18 模 Fock 和残差。只有复核或后续迭代满足原阈值才接受收敛，非有限的复核结果会报错。复核增加一次 Fock 计算，迭代编号保持不变。

`CUDA_SCF_PHASE` 记录各阶段的交换和轨道乘积模数。设备能力、矩阵规模、重叠矩阵秩或工作区不适合时，轨道乘积保留 FP64，记录 `orbital_moduli=0`。`CUDA_SCF_PRECISION` 给出初猜后的 `fast_evaluations`、`final_evaluations` 和 `final_moduli`，原生 FP64 的模数记为 0。
