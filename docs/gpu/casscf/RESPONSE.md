# CASSCF 解析响应

[Force::compute](../../../src/grad/force.cc) 为梯度和导数耦合读取目标，按[响应配置](../common/DISPATCH.md)建立一次 `cas_response::Session`。[参考态导数](../../../src/multi/casscf/casgrad.cc)使用收敛轨道、CI、原始 AO 积分和目标密度。微扰的 [Y 右端](../caspt2/RESPONSE.md)也使用相同的耦合微扰求解器。

1. [CPCASSCF](../../../src/grad/cpcasscf.cc) 将轨道与 CI 方向投影到独立空间。在约定右端符号下，求解 $A^\mathsf{T} Z=-Y$。每个目标保留自己的残差和收敛状态。`solve_batch` 共享参考部分，`form_native_z_sigma_batch` 或 `form_z_sigma_batch` 生成算子作用。
2. `complete_orbital_sigma_batch` 可调用 [orbital_df](../../../src/grad/cas_response.cu)。设 $b$ 个右端、$o$ 个占据轨道，先以 $q\times n\times n$ 的 DF 与 $n\times o\times b$ 的方向收缩，再乘占据块并累加。主项为 $O(qn^2ob+qno^2b)$。按 AO 和占据列分块，避免每个乘积都下载中间面板。预算不足时保持原累加器，执行主机收缩。
3. [Immutable](../../../src/util/math/cas_response.h) 仅在所指输入不变时允许跨作用复用。会话跟踪缓存、上传、下载和输出同步。小乘积、无设备会话或不支持的布局仍由 CPU BLAS 处理。
4. `ZResponseDensity::compute_batch` 组合响应密度。主机组织积分导数、核项与目标输出，适用的[壳块](../../../src/grad/cas_shells.h)可以合并收缩。最终梯度和耦合按原子顺序返回 `GradFile`。
