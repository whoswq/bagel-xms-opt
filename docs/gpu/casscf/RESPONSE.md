# CASSCF 解析响应

[Force::compute](../../../src/grad/force.cc) 为梯度和导数耦合读取目标，按[响应配置](../common/DISPATCH.md)建立一次 `cas_response::Session`。[参考态导数](../../../src/multi/casscf/casgrad.cc)使用收敛轨道、CI、原始 AO 积分和目标密度。微扰的 [Y 右端](../caspt2/RESPONSE.md)也使用相同的耦合微扰求解器。

1. [CPCASSCF](../../../src/grad/cpcasscf.cc) 将轨道与 CI 方向投影到独立空间。在约定右端符号下，求解 $A^\mathsf{T} Z=-Y$。每个目标保留自己的残差和收敛状态。`solve_batch` 共享参考部分，`form_native_z_sigma_batch` 或 `form_z_sigma_batch` 生成算子作用。
2. `complete_orbital_sigma_batch` 可调用 [orbital_df](../../../src/grad/cas_response.cu)。设 $b$ 个右端、$o$ 个占据轨道，先以 $q\times n\times n$ 的 DF 与 $n\times o\times b$ 的方向收缩，再乘占据块并累加。主项为 $O(qn^2ob+qno^2b)$。按 AO 和占据列分块，避免每个乘积都下载中间面板。预算不足时保持原累加器，执行主机收缩。
3. [Immutable](../../../src/util/math/cas_response.h) 仅在所指输入不变时允许跨作用复用。会话跟踪缓存、上传、下载和输出同步。小乘积、无设备会话或不支持的布局仍由 CPU BLAS 处理。
4. `ZResponseDensity::compute_batch` 组合响应密度。主机组织积分导数、核项与目标输出，适用的[壳块](../../../src/grad/cas_shells.h)可以合并收缩。最终梯度和耦合按原子顺序返回 `GradFile`。

## CSF 响应

独立的 SA-CASSCF 解析导数具有零 CI 右端。已选单重态 CSF、参考根与表维度相符、主存余量足够且响应会话可用时，[梯度入口](../../../src/multi/casscf/casgrad.cc)沿用参考态的 CSF 表及既有的 FGMRES 求解。将构造右端时已有的占据 DF 和半变换交给响应求解器。保留按目标投影、原始迭代上限和真残差核验。其余情形沿用行列式求解。原生 Z 返回 $\langle C|E|Z\rangle$，独立 CASSCF 需要 $\langle Z|E|C\rangle$，因此一体密度转置，二体密度分别交换两对指标。完整耦合仍使用非对称的跃迁密度。

CASSCF 和 XMS 共用[设备 CSF 作用](../../../src/grad/z_ci.cuh)。每次求解只登记一次激发表、参考向量和对称轨道对面板。对每个试探方向，分别计算两个轨道顺序的激发列并保留两者之和。有序列用于响应密度的 Gram 矩阵，求和结果用于活性 Hamiltonian 的作用。将单电子项追加在两电子矩阵末列，批量处理各个参考态。中间结果保留到诱导 Hamiltonian 就绪，再合并两项并做一次稀疏归约。只有小型 Gram 矩阵和最终 CI 作用需要回传。此处内积维度短，采用原生 FP64。

只支持一个或两个右端。常驻数据至多占响应预算的三分之一，临时工作区与轨道作用交替使用。每种右端数第一次应用时，用原主机作用核对 Gram 和最终 CI 像。检查失败保留主机结果，设备失败时从原试探方向重建所需中间量。按 `CAS_RESPONSE_STAGE` 的 `z_ci_trial`、`z_ci_image` 核对次数与偏差。独立的 `csf_audit` 可把解展开到行列式基上再算残差。

## 重复 Z 作用的预收缩

已登记且不再修改的占据块 $F$ 和原始 AO 三中心积分 $D$ 可以构造[预收缩算子](../../../src/grad/z_operator.cuh)。先逐字节确认每对 $D_{quv}=D_{qvu}$，只保存 AO 上三角。占据对保持有序，不要求跃迁密度对称。对每个试探方向 $b$ 计算

$$
G_{ji,\{u,v\}}=\sum_q F_{qji}D_{quv},\qquad
Y_{vi}^{(b)}\mathrel{+}=2\sum_{uj} G_{ji,\{u,v\}} Z_{uj}^{(b)}.
$$

构造一次需要 $O(qn^2o^2)$ 工作量，存储 $8o^2n(n+1)/2$ 字节。每次作用的工作量为 $O(bn^2o^2)$。预收缩前检查规模、占据对数、设备常驻数据、面板和后续工作区。任一输入注销即释放算子。未登记、非对称、规模不合适或空间不足时保留直接 DF 收缩。

启用响应时，快速档和高精度档均可尝试 20 模预收缩。构造按形状选择[受检查的 INT8 或双精度乘积](../common/PRECISION.md)，每个方向按固定顺序做 FP64 归约。首次完整作用与原来的主机两步收缩独立比较。非有限值或检查失败时不写回累加器，改走主机。求解器保留原有真残差检查。

日志 `CAS_RESPONSE_Z_PAIRS` 中的 `requested` 表示请求值，`moduli`、`int8_calls` 与 `fp64_calls` 表示实际采用的乘积。探针单列，`ratio` 仅代表首个形状的试算。完整作用次数和核对结果见 `CAS_RESPONSE_STAGE name=z_pairs`。

## 三中心积分导数

[生成器](../../../src/integral/cuda/tables.py)为球谐主基 s 至 f、辅助基 s 至 g 生成 50 种角动量组合的分派。[设备内核](../../../src/integral/cuda/df_gradient.cu)按壳对角动量和原始高斯收缩长度分组。主机按面板打包两个 AO 顺序的密度，对角壳对只计一次。设备在 Rys 递推中收缩一个或两个目标，利用平移不变性恢复第三个中心，按壳归约后才回传。主机按原始原子编号累加。

设备临时区上限取响应余量、实时空闲显存的一半及 256 MiB 的最小值。可读取主存余量时还受其十六分之一限制。两个锁页缓冲区交替使用，允许主机在设备处理上一块时准备下一块。无需磁盘文件。超出角动量、表示、内存或目标数限制的任务仍可由主机生成壳块。所有面板计算完成且数值有限后才写入结果。核验模式对比加入其他贡献前的完整三中心项。查看 `CAS_RESPONSE_DF3` 的面板数、锁页字节数和传输量。
