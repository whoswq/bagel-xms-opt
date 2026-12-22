# XMS-CASPT2 能量

[Smith::compute](../../../src/smith/smith.cc) 接收 `method=caspt2`、参考态、冻结和分块信息。标准能量任务先独立完成 [CASSCF](../casscf/FLOW.md)，也可用已保存的参考态。[CASPT2Energy](../../../src/smith/caspt2energy.cc) 和[解析响应](RESPONSE.md)支持内嵌参考求解。各入口共用[配置](../common/DISPATCH.md)，需要编译 SMITH。

## 参考空间和积分

1. [SMITHInfo](../../../src/smith/smith_info.cc) 和 [SpinFreeBase](../../../src/smith/spinfreebase.cc) 组织占据、活性和外部轨道、分块及态权重。XMS 在参考空间对角化态平均 Fock 的投影，旋转参考态。$r$ 个态的小矩阵对角化为 $O(r^3)$。保留变换以构造最终态及其响应。
2. [MO 积分](../../../src/smith/moint.cc)使用完整白化三角 DF 或主机原始 AO。后者在设备上分块白化。[Fock 内核](../../../src/smith/caspt2/cuda/fock.cu)合并闭壳、活性和密度加权活性的半变换。对 $q$ 个辅助函数、$n$ 个 AO 和 $o$ 个变换列，工作量为 $O(qn^2o)$，半变换为 $O(qno)$。主机半正则化后，第二次变换利用已有半变换并施加相应旋转。
3. [build_gram](../../../src/smith/caspt2/cuda/k2ext.cu) 读取 $q\times p$ 的 MO 因子 $L$，将 $L^\mathsf{T}L$ 写入 SMITH 块。计算量为 $O(qp^2)$。完整路径为 Gram 和重排区预留最多两份 $p^2$ 个 FP64 元素。空间受限时按目标块生成下三角面板，对角用 SYRK，非对角用 GEMM，写入相应正反块。边长 $b$ 的输出暂存只需 $O(b^2)$，另计因子及主机目标。无法容纳面板时回到可用主机输入。
4. [密度矩阵](../../../src/ci/fci/fci_rdm.cc)和 [CSF 设备收缩](../../../src/smith/caspt2/cuda/rdm.cu)生成各态及跃迁密度。按组态行分块，复用激发表及 D/F 面板。若 $N$ 个组态的两个面板分别有 $u,v$ 列，Gram 乘法为 $O(Nuv)$，保存 $uv$ 个结果。高阶项优先直接形成 Fock 加权结果。SS-SR 省略非对角 RDM4F 时仍生成所需的跃迁 RDM1–3。空间不足时减少跨态缓存，主机处理正规序修正和不适用的表示。
5. [CASPT2::solve](../../../src/smith/caspt2/CASPT2.cc) 准备正交变换、分母和[振幅](AMPLITUDES.md)。主机构造并对角化厄米化的有效 Hamiltonian，给出每个 XMS 态的能量与旋转矩阵，导数任务继续使用这些对象。

`CASPT2_GPU_FOCK` 的 `source` 表示因子来源，`host_ao` 表示是否同时保留原始 AO。`CASPT2_GPU_K2EXT_PLAN` 区分完整与面板路径。多进程、归档、不同设备或其他消费者可使设备交接失效。若仅有设备白化数据，回退前须取回可读的完整白化三角。
