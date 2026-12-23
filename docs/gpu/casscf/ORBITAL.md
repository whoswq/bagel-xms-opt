# 轨道梯度与微迭代

[CASSecond::compute](../../../src/multi/casscf/cassecond.cc) 取得轨道 $C$、一二阶密度和白化三中心积分 $B^P_{\mu\nu}$ 后构造轨道更新。符号见[主流程](FLOW.md)，记 $o=c+a$。

1. [半变换](../../../src/multi/casscf/cuda/df/active.cuh)计算 $U^P_{\mu i}=\sum_\nu B^P_{\mu\nu}C_{\nu i}$，再左乘所需轨道。首步为 $O(qn^2o)$，完整缓存为 $O(qno)$。活性两电子积分由变换结果的 Gram 矩阵得到，利用实数轨道对称性，计算量为 $O(qa^4)$。主机和设备分别使用[投影 DF](../../../src/casopt/df_projected.h)和[驻留或分块表示](../../../src/multi/casscf/cuda/resident.cuh)。
2. 主机组合闭壳与活性 Fock、二阶密度贡献 Q，并取广义 Fock 的反对称部分。在双占、活性和虚轨道空间之间优化 $d=ca+cv+av$ 个独立转动。对称性和冻结约束可进一步缩小空间。
3. [分母](../../../src/casopt/denominator.h)按输入选择对角近似或批量构建。CC、CA 和 AC 块用完前可占用空闲响应区，最多 $qo^2$ 个元素。两种混合投影分别生成。分母的内积以双精度累加。
4. [松弛 Hessian](../../../src/casopt/relaxed_hessian.h)和[设备作用](../../../src/multi/casscf/cuda/orbital/hessian.cuh)对方向 $x$ 计算约化作用 $(H_{oo}-H_{oc}H_{cc}^{-1}H_{co})x$。下标表示轨道与 CI 分块，逆作用仅在允许的投影空间内求解。可保持 $m$ 个方向及像，存储为 $O(dm)$，避免显式存储 $d^2$ 个矩阵元。
5. [微迭代](../../../src/multi/casscf/cuda/orbital/micro.cuh)与[投影 RFO](../../../src/casopt/projected_rfo.h)求受信赖半径限制的步长。仅在快速档的 14 模阶段使用 FP32 倒数预条件，异常分母和 18 模校正阶段使用 FP64。[轨道更新](../../../src/multi/casscf/cuda/orbital/update.cuh)生成下一组系数，由下一宏步核对实际能降。

启用[分段精度](../common/PRECISION.md)时，在 DF 白化和初始 FCI 完成后、首个宏步开始前调用 `begin_iterations()`。乘积计划按形状和模数区分。切换时清除旧编码缓存，重建缩放因子。快速档在末期由 `begin_correction()` 切至 18 模。移交下游方法前由 `begin_pt2()` 恢复准备阶段的模数。日志 `CUDA_CAS_HALF` 和 `CUDA_CAS_GEMM` 的 `phase` 表示试算时点。按 `CUDA_CAS_USAGE` 分阶段统计实际采用的半变换与稠密乘积，包含后续缓存命中，计数不含白化和独立 Gram 内核。

### 直接半变换

[轨道内核](../../../src/multi/casscf/cuda/ozaki/orbital.cuh)从白化的三角 DF 直接读取 AO 行。[INT8 乘法核](../../../src/gpu/int8_mma.cuh)每个线程块读取 32 行，异步载入相邻的两组右端片段，在共享内存中暂存。14 和 18 模各自使用完整模数集合确定缩放，分两组计算 INT8 Tensor Core 乘积，最后用全部余数一次重建 FP64 结果。分组只影响并行方式。每组一个线程束负责一个模数，18 模每组用 9 个线程束。读取 32 行需要 256 个线程，14 模每组的 7 个计算线程束加 1 个只参与读取、编码和同步的线程束。每组的模数表用 `__grid_constant__` 声明，供各线程束按编号直接读取，避免编译器将整张表复制到每个线程的局部栈中。

模数决定整数编码位宽、共享内存布局和余数重建所用的常量。上述两组等长的实现要求模数为偶数，编码还需满足缩放后绝对值小于 $2^{70}$。新增模数需要对应的模板实例和逐值核验。

14 和 18 模也支持 Hessian 作用中的[两个转置收缩](../../../src/multi/casscf/cuda/df/reduce.cuh)和[融合投影](../../../src/multi/casscf/cuda/ozaki/project.cuh)。收缩可缓存已编码的左矩阵，按可用空间选择分块或流式执行。投影比较直接计算与 INT8 Tensor Core 内核。用 `CUDA_CAS_REUSE`、`CUDA_CAS_PROJECT_HITS` 及 `CUDA_CAS_ORBITAL_HITS` 核对实际采用次数。各项保留通用乘积和原生 FP64 回退。

[驻留计算](../../../src/multi/casscf/cuda/resident.cuh)在 AO 数为 32 至 4096、列数不超过 96 时，让 32、64 或 96 列的直接内核同时与原生 FP64 和通用 Ozaki II 比较。还需检查设备指令、共享内存、索引范围和工作区容量。使用真实面板逐值核对同模数 GEMMul8 的输出。只有全部有限、一致且实测耗时低于其余两条路径较快者的 99% 时，才在行缩放因子就绪后复用该内核。缓存按列数与模数区分，试算失败或预算不足时保留常规选路。

### 复用与融合

1. 同一宏步中，第二项交换收缩的占据对权重 $R^P_{ij}$ 保持不变。若[归约缓存](../../../src/multi/casscf/cuda/df/reduce.cuh)尾部可容纳 $n(n+1)o^2/2$ 个双精度数，尝试构造 $G_{\{\mu,\nu\},ij}=\sum_P B^P_{\mu\nu} R^P_{ij}$。仅压缩对称 AO 对，保留两个占据指标的顺序。对方向 $T$，[一次收缩](../../../src/multi/casscf/cuda/df/trial.cuh)给出 $-\tfrac14\sum_{\nu i}G_{\{\mu,\nu\},ij}T_{\nu i}$。准备成本按上个宏步的方向数分摊，首次按设备带宽与乘积吞吐量估计，再按实际构造、作用及原路径耗时选择。首次核对整块结果，失败保留原路径。模数切换后重新测量。查看 `CUDA_CAS_PAIRS` 和 `CUDA_CAS_REUSE` 的 `pair_hits`。
2. 第一项交换投影按一次编码和两次方向作用比较初始化和命中成本。DF 响应完成后，[两个 FP64 内核](../../../src/multi/casscf/cuda/orbital/update.cuh)分别形成密度乘积中间量并合并 CA、VA、VC 三个分量。复用试探和响应临时区。首个方向由原始 GEMM 给出，同时按全方向范数核验融合结果，误差达标且实测受益才切换。日志见 `CUDA_CAS_HESSIAN_FINISH`。
3. [信赖域投影](../../../src/multi/casscf/cuda/ci/trust_region.cuh)在 64 阶以内向主机传回新增列及梯度内积，由 LAPACK 和共用 RFO 求解器返回系数与标量。Krylov 基、像、残差和完整投影保留在设备上。阶数超限或主机求解失败时，cuSOLVER 可直接接续。14 模阶段的预条件先用 FP32 倒数，再以 FP64 做一次 Newton 修正。极端分母及其他阶段沿用 FP64。查看 `CUDA_CI_TR` 的 `host_projected` 和 `fp32_seed`。

按[设备核验流程](../DEVELOPMENT.md#回归与归档)运行 `check_mma` 和 `check_schedule`。后者覆盖矩形轨道、非对称输入、跨宏步缓存失效和主机小投影失败后的设备回退。

显存不足时先缩小缓存和面板，不能驻留的微迭代由主机控制。保留[信赖域](../../../src/casopt/trust_region.h)的重试、负曲率和停止条件。显式轨道外推仅在满足[外推条件](../../../src/casopt/orbital_extrapolation.h)时使用。
