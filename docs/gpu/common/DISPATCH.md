# 从任务输入到实际后端

[run_bagel_](../../../src/run_bagel.cc) 在构造几何、预估主机 DF 和派发计算前调用 [resolve_blocks](../../../src/util/cuda/options.h)。解析只作用于本次输入副本，每个分子块重置继承范围。普通输入保留 CPU 路径，CPU 构建收到全局设备请求会明确报错。

在 `molecule` 中增加以下字段即可请求单卡。

```json
"gpu": {"enabled": true, "precision": "fast"}
```

[精度](PRECISION.md)仅有 `fast`（默认）、`accurate` 和 `fp64`。全局启用 GPU 后，`casscf_opt.gpu`、`smith_opt`、`nevpt2_opt`、[CCSD、CCSD(T)](../cc/FLOW.md)、[基态 CC3](../cc/CC3.md) 和 [EOM-CC3](../cc/EOM_CC3.md) 的 GPU 阶段继承这一档。方法块显式填写的 `precision` 必须与全局一致。独立启用方法块时可在该块选择精度。程序拒绝手工指定模数或切换策略。

1. `device` 是可见设备中的序号，默认 0。`memory_fraction` 是 (0,1] 内的比例，全局继承时缺省 0.95。兼容构建的 RHF 和[ROHF 或独立 UHF](../rhf/FLOW.md#开壳层-rohf-与-uhf) 在原子初猜、设备积分、自动或压缩存储（含流式）下默认使用驻留流水线。积分来源、验证模式和 DF 存储方式先限制可选布局。
2. `casscf_opt.gpu` 可逐项覆盖设备和资源设置。独立 CASSCF 和 `forces.method` 内的 CASSCF 或 CASPT2 共用此规则。显式关闭 `casscf_opt.enabled` 或 `casscf_opt.gpu.enabled` 可保留主机参考态。开壳层串联使用 ROHF、选轨与完整的双重态 CSF 表，支持内嵌 CASSCF 或 SS-SR XMS 的解析响应。仅在方法块配置 GPU 也可从 CPU RHF 或归档起算。内部 `_gpu` 由程序创建。
3. 解析导数的 `casscf_opt.gpu.response` 独立控制响应会话。全局启用时缺省请求响应。解析导数需保留[原始主机 AO 与配套度量](../rhf/DF.md)，不能把 RHF 左白化积分与原始度量混用。
4. CASPT2 将外层 `smith_opt` 与 `smith.smith_opt` 按键合并，内层优先。[parse_config](../../../src/smith/smith_opt_config.h) 提供能量、顺序和批量 λ 共用的选项。全局启用时，缺省请求 V2、DF、RDM、子空间及残差。关闭 `gpu_subspace` 时不再自动请求残差。仅选择 `gpu_df` 可从主机上传。显式关闭 `smith_opt.enabled` 可保留原始主机实现。
5. `nevpt2_opt.backend` 决定逐态微扰路径。无全局请求时默认 `reference`，继承设备配置时默认请求 `cuda` 和 `gpu_gram`。SMITH 内收缩 MRCI 使用 CPU 队列。[非收缩 MR-CISD](../mrci/FLOW.md#非收缩-mr-cisd)有独立的单卡研究入口。

仅同设备、相邻且表示兼容的消费者可取得白化 DF。分别关闭 `reuse_cas_df` 和方法级 `reuse_df` 可隔离两次交接。使用独立设备限额、不同拟合基或其他消费者时检查[实际交接条件](../../../src/casopt/pt2_handoff.h)。NEVPT2 复用时还要确保上游变换例程符合本次精度要求。

`GPU_REQUEST` 记录请求。核对 `CUDA_RESIDENT_SCF`、`CUDA_CASSCF`、`CUDA_CAS_LEASE`、`CASPT2_GPU_FOCK`、`CASPT2_GPU_K2EXT_PLAN`、`CAS_RESPONSE` 和 `NEVPT2_RESULT` 确认执行情况。小规模、预算、求解器限制及失败回退会使同一作业混用多个后端。
