# CI 和约化密度

[CASSCF 宏迭代](FLOW.md)在固定轨道上调用 [原生 CSF 参考求解器](../../../src/ci/fci/native_csf/native_reference.h)。输入为活性一、二电子积分、激发表及初始向量。输出为 $r$ 个根的能量、向量和态平均密度。行列式求解仍由 [FCI](../../../src/ci/fci/) 提供。

## 表示选择

在 $N$ 个 CSF 上求 $HC=CE$。[make_cas_ci](../../../src/multi/casscf/cuda/ci/ci.cu) 接收压缩行表、CSF 与行列式之间的变换及硬件信息。[规划器](../../../src/multi/casscf/cuda/ci/plan.h)核对索引范围、连接数、根数和可用空间。

- 小空间可[装配矩阵](../../../src/multi/casscf/cuda/ci/matrix.cuh)并全对角化。实对称稠密矩阵存储为 $O(N^2)$，全谱求解为 $O(N^3)$。
- 可容纳显式稀疏矩阵时，含 $L$ 个非零元的矩阵对 $b$ 列的[乘法](../../../src/multi/casscf/cuda/ci/spmm.cuh)约需 $O(Lb)$ 次运算。积分更新后刷新数值。
- [隐式作用](../../../src/multi/casscf/cuda/ci/sigma.cuh)先将单激发生成元作用于向量，再收缩成对活性指标和逆向激发。设单激发连接数为 $K$，完整面板乘法的主要工作为 $O(Kb+Nba^4)$，中间面板为 $O(Nba^2)$。对角元保留自连接和重复目标的交叉项。占据数缓存只用于通过结构及作用检查的扩展。表或预算不适用时回到主机 CI。

## Davidson、密度和响应

初始子空间由低对角元选取，已有向量可作初猜。对 $m$ 个方向保存向量与 Hamiltonian 像，需 $O(Nm)$ 存储。投影到小矩阵后计算 Ritz 对，以 $HC_I-E_I C_I$ 生成校正。积分改变后必须重算像。

[增量 Davidson](../../../src/multi/casscf/cuda/ci/davidson.cuh) 在扩展超出容量时检查根数、待加列、QR 宽度及临时空间。允许重启时保留 Ritz 向量，加入校正并重算投影。试探像不满足保护条件时用通用求解器处理，保留迭代上限与独立真残差核对。

一、二阶密度由生成元作用和 [Gram 收缩](../../../src/multi/casscf/cuda/ci/gram.cuh)得到，输出大小分别为 $a^2$、$a^4$。按态权重合并供 Fock 和轨道梯度使用。跃迁密度保留 bra、ket 顺序。[Schur 作用](../../../src/multi/casscf/cuda/ci/schur.cuh)在参考根正交补中处理 CI 响应。
