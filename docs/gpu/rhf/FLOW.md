# 闭壳层 DF-RHF

[run_bagel_](../../../src/run_bagel.cc) 读取分子和 `hf`。常规 CPU 入口为 [RHF](../../../src/scf/hf/rhf.cc)，可显式选用[补偿 DF](../../../src/scf/hf/compensated_df.h)。[RHFOptions](../../../src/scf/hf/cuda/job.cc) 检查单进程、球谐基、辅助基、初猜及后续消费者，决定几何构造时立即、延迟或并行准备主机 AO。磁场、周期性、重启等不支持的全局请求会报错。

1. [CudaRHF::startup](../../../src/scf/hf/cuda/rhf_cuda.cc) 准备单电子矩阵、正交化、初猜与 [DF 后端](DF.md)。重叠矩阵 $S$ 与核哈密顿量 $h$ 均为 $n\times n$，须来自同一几何。
2. 从占据系数 $C_o$ 构造 $D=2C_oC_o^T$，以 $F=h+J[D]-K[D]/2$ 构造 Fock。DIIS 使用非正交基残差 $FDS-SDF$。对角化求解 $FC=SC\varepsilon$，主要开销为 $O(n^3)$，历史存储与 DIIS 深度及 $n^2$ 成正比。
3. [驻留迭代](../../../src/scf/hf/cuda/resident.cu) 需要原子初猜和可用的流水线。设备保留轨道、密度与可容纳的历史，主机控制停止条件。普通路径可由主机对角化和更新。
4. 收敛后 `conv_to_ref` 保存能量、系数和占据数。相邻 [AVAS](../active_guess/FLOW.md) 可继续使用 Fock 和重叠矩阵。主机工作线程完成后才发布结果，异常时丢弃未完成的数据。设备 DF 的消费者由 [RHFJob](../../../src/scf/hf/cuda/job.cc) 预先识别。
