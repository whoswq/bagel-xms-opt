# GPU 精度

在 `molecule.gpu` 中设置 `"enabled": true`，用 `precision` 选择整项作业的精度。默认 `fast`，单卡数值对照使用 `accurate`，原生双精度使用 `fp64`。方法块继承[分子设置](DISPATCH.md)。各档沿用相同的物理模型、截断值和收敛标准。

| 模式 | 关键矩阵与初猜 | 迭代中适用的乘积 | 收敛复核 |
| --- | --- | --- | --- |
| `fast` | 20 模 | 14 模，末期自动切至 18 模 | 18 模 |
| `accurate` | 20 模 | 18 模 | 18 模 |
| `fp64` | 原生 FP64 | 原生 FP64 | 原生 FP64 |

表中数字表示 [Ozaki II](../../../src/util/cuda/ozaki.h) 乘积所用的模数个数。`fast` 和 `accurate` 的驻留 RHF、ROHF、UHF 都用 [20 模谱修正和白化](../rhf/DF.md)，CASSCF 的准备和移交微扰也使用 20 模。[K2ext](../caspt2/FLOW.md)、[Z 方程的只读预收缩](../caspt2/RESPONSE.md)和 [SC-NEVPT2](../nevpt2/FLOW.md) 的适用乘积均请求 20 模。Z 方程的方向作用、累加和真残差检查保留 FP64。只有 `fast` 允许预条件器使用 FP32 倒数初值和自适应校正。

双重态 CASSCF 和 SS-SR XMS-CASPT2 的能量、梯度与导数耦合沿用同一策略。按 `CUDA_CI_TR` 的 `fp32_seed` 和 `CASPT2_GPU_ITERATION` 的 `fp32_steps` 分别核对初值与预条件更新。`requested` 和 `correction_moduli` 表示策略请求，实际 Ozaki II 调用看 `int8_calls` 和 `correction_int8`。小活性空间的收缩可始终使用原生 FP64。

[驻留 HF](../rhf/FLOW.md#驻留-hf-的精度) 的残差乘法和 ROHF 自然轨道变换在 `fast` 与 `accurate` 下按矩阵形状选择 18 模 Ozaki II 或原生 FP64。首次试算比较耗时和输出误差，后续迭代直接复用选择。`fp64` 不试算。DIIS 内积、线性方程求解和外推使用原生 FP64。

## 快速档的切换条件

以下各处 $\tau$ 表示对应求解器自己的收敛阈值。切换只提高计算精度。

- [驻留 RHF、ROHF、UHF](../rhf/FLOW.md) 的残差 RMS 降至 $\max(100\tau,\sqrt{\epsilon_{\mathrm{FP64}}})$ 或以下时清空 DIIS 历史，在同一密度重算 Fock 和残差。出现非有限值也触发复核。
- [二阶 CASSCF](../../../src/multi/casscf/cassecond.cc) 在上一宏步的轨道梯度 RMS 不超过 $20\tau$ 时切换。若 14 模阶段直接达到收敛条件，则切至 18 模，在同一组轨道上重建积分、重解 FCI 并复核轨道梯度。
- [驻留 T 和 λ 方程](../../../src/smith/caspt2/resident_solver.h) 的残差不超过 $32\tau$ 时切换。若此前实际采用过 14 模乘积，则从当前解重启，重新计算算子作用和残差，再判断收敛。

## 实际执行与核验

[XMS 导数的 CI 投影](../caspt2/RESPONSE.md)及[导数图的大矩阵乘积](../caspt2/FLOW.md#收缩代价模型)在快速档试选 14 模，高精度档试选 20 模。模数个数决定余数系统能够恢复的整数范围。14 模比 20 模少 30% 的模乘工作，同时也缩小了恢复范围。实际收益还取决于范围扫描、编码、重构和矩阵形状。Y 右端两档仍试选 20 模。单激发和投影结果可驻留时，CI 投影按每个双激发行块的实际尺寸筛选，包括较短的末块。比较对象为同一右端的分组 FP64 乘积。CI 标量列、direct4 归约、导数图的标量迹与密度投影、分母的本征问题均保留 FP64。`fp64` 跳过编码及低精度试算。

[通用乘积](../../../src/util/cuda/ozaki.cuh)按设备能力、矩阵形状、指数范围和工作区筛选。试算结果与原生 FP64 结果 $A,B$ 须满足 $\|A-B\|_F\le10^{-12}\max(1,\|A\|_F,\|B\|_F)$。不适用或核验失败的乘积保留原生路径，自动选路还要核对速度。K2ext 对角和边界另有专用规则。

检查 [阶段日志与调用次数](../DEVELOPMENT.md#单卡精度对照)以区分请求、试算和实际采用。`--gpu-reference` 指向同方法、同任务的单个 `accurate` 运行目录。该参照用于衡量不同精度档的差异，仍需结合固定输入检查与独立误差估计解释结果。
