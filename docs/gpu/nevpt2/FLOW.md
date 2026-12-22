# 强收缩 NEVPT2

[NEVPT2::compute](../../../src/pt2/nevpt2/nevpt2.cc) 从 CASSCF 或已保存的参考态读取指定根的波函数、冻结空间、轨道和 DF。输出该根的八项二阶贡献、相关能及总能量。标准任务选基态。单根求解没有构造多态有效 Hamiltonian。

## 参考态和活性空间

1. `init_reference` 和 `compute_fock` 准备该态的密度、Fock 及半正则轨道。单进程同设备任务可通过 [finish_nevpt2_df](../../../src/multi/casscf/cuda/df/nevpt2.cuh) 复用兼容的白化因子。态平均 Fock 不可代替当前根的 Fock。无此交接时使用主机积分。
2. `reference` 经 [FCI](../../../src/ci/fci/fci_rdm.cc) 生成完整高阶密度及[原始矩阵](../../../src/pt2/nevpt2/nevpt2_mat.cpp)。`blocked` 保留四阶密度，以 [CPU 分块](../../../src/pt2/nevpt2/blocked.h)组织收缩。二者均保留八指标数组，随活性轨道数 $a$ 以 $O(a^8)$ 增长。
3. `projected` 和 `cuda` 通过[投影](../../../src/pt2/nevpt2/projected.h)形成 A3、A3t 所需的双向收缩。设 $p=a^2$、$h=p(p+1)/2$，双激发列 $B$ 为组态数 $N$ 乘 $h$。以不同积分方向加权得 $N\times p$ 的 $Z$，按行分块累计 $B^\mathsf{T}Z$。工作量为 $O(Nhp)$，每个结果为 $hp$ 个元素。保留两种方向，不假定数值积分严格对称。[设备 Gram](../../../src/pt2/nevpt2/cuda/gram.cu)不可用时重新执行主机投影。

## 外部空间

对每个外部标号 $l$，记强收缩扰动态范数平方为 $N_l$，Dyall Hamiltonian 矩阵元为 $D_l$。贡献为 $N_l/(E_0-D_l/N_l)$。程序分别处理轨道能、简并因子和各类范数截断，计算每一项的比值后再求和。

[设备外部收缩](../../../src/pt2/nevpt2/cuda/external.cu)融合无撇的 $0,\pm1,\pm2$ 五个扇区。双占数 $c$ 和虚轨道数 $v$ 增长时，外部双激发可有 $O(c^2v^2)$ 项，按内存预算分块，避免保留完整四指标结果。带撇三项仍由主机计算。设备失败时主机重算整组五项。复数及不支持的并行配置使用原有实现。核对 `NEVPT2_RESULT`、`NEVPT2_CUDA_GRAM` 和回退记录，分别判断投影与外部收缩的后端。
