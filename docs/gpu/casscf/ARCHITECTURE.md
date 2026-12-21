# CASSCF 架构与交接

1. 在联合输入中使用 `molecule.gpu`。从独立参考波函数出发时使用 `casscf_opt.gpu`。同一作业不能同时开启两处。`active_guess` 在 RHF 后选择活性空间，核对电子数、轨道编号和初始系数。
2. [RHFJob](../../../src/scf/hf/cuda/job.cc)检查原子初猜、流水线、二阶 TRAH、压缩白化布局、投影 Hessian、分批精确分母及活性缓存等条件。满足复用条件后，[ResidentDF](../../../src/df/cuda/resident_df.h)通过 `take()` 一次性转交设备缓冲。接收方核对设备、维度和布局。不满足条件时可在主机准备 DF。
3. 原始三中心积分需要配套的度量。谱白化复用要求显式设置 `reuse_cas_df=true`。已经白化的缓冲区使用单位度量，再次白化会改变哈密顿量。
4. [CASSecond](../../../src/multi/casscf/cassecond.cc)管理宏迭代、步长接受和收敛。设备端处理 DF 收缩、CI、RDM 和轨道响应。宏步改变轨道时须检查缓存依赖。微步复用同一线性化点的中间量。
5. `CasCIScope` 使 CI 后端在求解期间生效，离开作用域时恢复原上下文。先释放该作用域，再释放几何对象。

交接故障先看[缓冲检查](../../../tools/gpu/research/casscf/checks/check_lease.cu)，再沿[接口和内存约定](INTERNALS.md)核对所有权与精度。
