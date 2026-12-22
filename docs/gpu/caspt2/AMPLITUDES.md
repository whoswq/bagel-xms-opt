# 正交振幅和伴随求解

[CASPT2::solve_linear_orthogonal](../../../src/smith/caspt2/CASPT2.cc) 处理旋转后各参考态的源项、外部激发及分母。[正交化](../../../src/smith/orthogonal.cc)在重叠度量的保留空间中构造 $X^\mathsf{T}SX=I$。对维数 $k$ 的稠密度量，分解为 $O(k^3)$，存储为 $O(k^2)$。保留秩、位移和分母保护由输入和求解器决定。

## 算子和求解

1. 记含移位的正交算子为 $A$，源项为 $s$，振幅满足 $At=-s$。按目标构造的伴随右端 $g$ 满足 $A^\mathsf{T}\lambda=-g$。主机[残差](../../../src/smith/caspt2/orthogonal_residual.h)及[设备残差](../../../src/smith/caspt2/cuda/residual.cu)都保留各激发扇区的排列和自旋组合。
2. A1 Schur 路径消去外部双激发块 $D$，迭代作用为 $A_{11}-A_{12}D^{-1}A_{21}$，最后回代。能量队列只有在对角标记仅影响 aibj、投影和位移等条件均相容时才共享该源项。导数保留独立源项。设备分母的适用条件见[分母实现](../../../src/smith/caspt2/cuda/denominator.cu)和调用处。
3. 长度 $M$、宽度 $m$ 的振幅与像占 $O(Mm)$，新增投影列为 $O(Mm)$。仅设备[子空间](../../../src/smith/caspt2/cuda/subspace.cu)可用时，主机生成作用，设备保存列并返回方向。满足本地存储、融合更新、分母布局及 Schur 条件时，[常驻求解](../../../src/smith/caspt2/resident_solver.h)在设备生成残差、归一化、投影、更新和重启。主机解小矩阵，回传权重。
4. [预计算 λ](../../../src/smith/caspt2/CASPT2.cc)可对同一算子的兼容目标批量求解。不同右端独立判断收敛。缩小并发和子空间仍不可行时，使用保存的原始右端顺序求解。保留原始生成队列处理非正交或其他不兼容条件。

`CASPT2_RESIDUAL_TARGET` 记录输入和实际残差门限。`CASPT2_STATE`、`CASPT2_LAMBDA_STATE` 和 `CASPT2_GPU_LAMBDA` 分别提供逐态、顺序和设备批量证据。批量模式还应核对缓存命中和回退。并发时间之和只用于描述工作量。
