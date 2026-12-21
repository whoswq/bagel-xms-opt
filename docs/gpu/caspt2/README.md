# 单卡 XMS-CASPT2 能量

当前支持从固定的 CASSCF 归档运行 SS-SR XMS-CASPT2，也可以在单进程 GPU DF-RHF、可选的 `active_guess` 和 DF-CASSCF 后直接追加 `smith` 能量块。构建需要 `--enable-smith`，单卡计算另加 `--enable-cuda`。默认保留主机 DF 积分。直接衔接的能量计算可复用 CASSCF 的设备积分，条件和计时见[单卡交接实验](../../../tools/gpu/research/caspt2/DF.md)。[运行记录](../../../tools/gpu/research/caspt2/README.md)分开列出参考态和微扰阶段的时间、误差与覆盖范围。

[常驻求解对照](../../../tools/gpu/research/caspt2/RESIDENT.md)列出了迭代和内存的变化。[后续四例复测](../../../tools/gpu/research/caspt2/STAGES.md)分开报告分母、积分、RDM 和求解耗时。以下示例复用同一单重态 CSF 表。将文件名换成生成参考态时使用的表。归档必须保留 CI 向量。直接衔接时，只需把第二个块接到原输入的 `casscf` 后。

```json
{
  "bagel": [
    {"title": "load_ref", "file": "ref"},
    {
      "title": "smith", "method": "caspt2", "ms": true, "xms": true, "sssr": true,
      "frozen": true, "shift": 0.2, "shift_imag": true, "thresh": 1e-10,
      "maxiter": 200, "maxtile": 24,
      "ci_basis": "csf", "csf_table": "cas6.bgcsf",
      "smith_opt": {
        "enabled": true, "auto_codegen": 2, "caspt2_iter_profile": true,
        "gpu_rdm": true, "gpu_subspace": true, "gpu_residual": true,
        "gpu_df": true, "reuse_df": true, "ozaki": "off"
      }
    }
  ]
}
```

## 选项与计时

以下选项均在 `smith_opt` 内。GPU 布尔开关默认关闭，CPU 构建保留主机计算。使用独立归档时只需要 `gpu_df`。上例还打开了 `reuse_df`，同一个 SMITH 块可直接接到 GPU CASSCF 后。

| 目标 | 选项 | 日志中应看到的证据 |
|---|---|---|
| 用 GPU 计算 CSF 密度矩阵 | `gpu_rdm=true` | `CASPT2_GPU_RDM` 的 `backend=cuda`，跨 bra 复用时有 `reused=1` |
| 保留正交迭代子空间 | `gpu_subspace=true` | `CASPT2_GPU_SUBSPACE` 的 `steps` 与该态实际迭代步数一致 |
| 保留 A1 残差和重启向量 | 再加 `gpu_residual=true` | `CASPT2_GPU_RESIDUAL` 的 `steps`，以及 `CASPT2_GPU_SCHUR`、`CASPT2_GPU_DENOM` 的选路 |
| 用 GPU 做 Fock 和两次 MO 变换 | `gpu_df=true` | `CASPT2_GPU_FOCK` 的 `backend=cuda` 与 `CASPT2_GPU_K2EXT` 的 `device_factors=1` |
| 交接设备白化积分 | `reuse_df=true`，隐含 `gpu_df` | `source=casscf` 表示使用设备积分，`host_ao=0` 表示没有保留主机原始 AO 张量 |
| 试用 Ozaki II | `ozaki="auto"`，默认 `"off"` | `CASPT2_GPU_OZAKI` 的 `backend=ozaki` 且 `calls` 为正 |
| 开启算子检查 | `gpu_verify=true` | 检查各类算子的 `checked`、`failed`、`abs_fallback` 和 `reason` |

**PT2 单独计时取 `METHOD: SMITH`**。它不含 RHF、CASSCF 和归档加载。`caspt2_iter_profile=true` 可查看 `CASPT2_MO_PROFILE` 中的 Fock 和四指标积分、`CASPT2_RDM_PROFILE` 中的密度矩阵与分母，以及 `CASPT2_STATE` 中的逐态步数、残差和收敛状态。`CASPT2_ITER_PROFILE` 累加并发态的工作时间，不能作为墙钟。

## DF 积分、Fock 和源项

- `gpu_df` 启用[单卡 Fock 构造](../../../src/smith/caspt2/cuda/fock.cu)。归档输入取主机三中心积分的一个三角区，在 GPU 分块左乘拟合度量的逆平方根。闭壳、活性及按平均一阶密度加权的活性轨道共用一次半变换。GPU 返回闭壳 Fock、含活性贡献的 Fock 和带活性修正的单电子矩阵。CPU 做半正则化。GPU 复用半变换，第二次变换后再应用闭壳旋转，按 SMITH 的轨道块顺序写出因子并做 Gram 乘积。
- `reuse_df` 隐含 `gpu_df`。把上例的 `smith` 紧接在同一输入的 GPU 二阶 `casscf` 后，使用同一辅助基、单进程、本地存储和自动显存预算。支持的能量作业可直接读取两种布局的白化三角区。RHF 还需满足 [CASSCF 设备交接条件](../REFERENCE.md)才能省掉主机 AO 张量。多消费者、有中间步骤或显式显存上限时保留主机回退。归档输入没有跨进程设备缓存。设备工作区不足且没有主机 AO 副本时，回传白化三角区供 CPU 计算。设备数据已不可读时会报错。
- 查看 `CASPT2_GPU_FOCK` 中的 `backend=cuda source=casscf host_ao=0` 和 `CASPT2_GPU_K2EXT` 的 `device_factors=1`。前者表明没有保留主机原始 AO 张量，后者表明 Gram 直接使用设备因子。`source=host` 表明从主机上传。日志中的字节数只计对应阶段的显式工作区，Fock 数值不含从 CASSCF 借用的存储。
- 多态 SS-SR 的 [V2 源项](../../../src/smith/caspt2/CASPT2.cc)在常驻求解配置下检查生成队列。若仅外部双激发 aibj 依赖对角标记，主机一次完成两种积分排列、自旋组合和逆度量变换。所有根只读同一个正交源项。其余七个扇区按态计算。仅在投影残差、非零虚位移、收敛失败抛错等条件满足时采用。检查 `CASPT2_SHARED_SOURCE`。梯度、逐步能量及不符合该队列结构的输入保留完整路径。

## Ozaki II 试点

`smith_opt.ozaki` 默认 `"off"`，仅作用于 [K2ext 的 Gram](../../../src/smith/caspt2/cuda/k2ext.cu)，与 RHF 的 `gpu.ozaki2` 独立。需开启 `gpu_df`、`reuse_df` 或 `gpu_residual`。带 GEMMul8 的构建可选 `"check"` 逐项比对完整对称 Gram 与 FP64，或用 `"auto"` 实测相同尺寸的非对角方块。自动模式要求块宽至少 1024、辅助维度至少 512、单块乘加数至少 5×10⁸。只有首块满足完整范数门限且耗时低于原生 DGEMM 的 1/1.15，才复用该选择。对角块和尾块用 FP64。执行异常、超出数值范围、空间不足、缺少库或试算不通过时重算 FP64。查看 `CASPT2_GPU_OZAKI` 的 `backend`、`calls`、`reuse`、`reason` 和两项实测毫秒数。自动模式的毫秒数仅覆盖试算块。

## 执行范围

- [行列式密度矩阵](../../../src/ci/fci/fci_rdm.cc)与原生 CSF 均遵守 `sssr_offdiag_rdm4f`。启用优化后，SS-SR 多态批处理默认保留所有需要的跃迁 RDM1–3，仅为对角态生成 Fock 加权的 RDM4F。用 `full` 恢复完整面板。载入旧归档时仍按两个自旋空间重建行列式总数和压缩标志，归档格式不变。
- [A1 残差](../../../src/smith/caspt2/orthogonal_residual.h)对单右端的 arbs ↔ arbi 和 airs ↔ arbi 收缩按虚轨道块合并小矩阵乘法。Schur 路径利用交换对称性，合并转置与自旋组合。这是默认的 CPU 实现。多右端保持原实现。
- `gpu_rdm` 将单进程原生 CSF 规范三对索引路径的双激发、D/F 面板重排和前缀 Gram 乘法交给 [FP64 内核](../../../src/smith/caspt2/cuda/rdm.cu)。每个 bra 按显存、SM 数和 L2 容量选行块。显存足够时，在一次计算内跨 bra 复用激发表和所有态的 D/F，结束后释放。显存不足时尝试逐 bra 计算。主机完成正规序修正。设备返回的面板在活性轨道数至少为 8 时按连续列展开。行列式输入可省略 `ci_basis` 和 `csf_table`，密度矩阵留在 CPU。
- `gpu_subspace` 在单进程、本地存储、A1 Schur、融合更新和分母视图均可用时，将每个态的正交振幅、σ 历史、右端与分母保存在[设备](../../../src/smith/caspt2/cuda/subspace.cu)。每步传入新向量对并取回下一搜索方向。[主机](../../../src/smith/caspt2/subspace_products.h)解小矩阵并保留恢复所需的向量与权重。空间装满时丢弃第二列，丢弃前和求解结束时取回已更新的首列。传输失败时只重算尚未取回的区间。容量支持 2–32。梯度与多右端求解不启用该路径。
- `gpu_residual` 与 `gpu_subspace` 一起启用[常驻求解](../../../src/smith/caspt2/resident_solver.h)。单右端能量求解只打包一次右端和保留秩系数。每个态在设备上生成预条件分母和 A1 对角项，执行[七组 FP64 收缩](../../../src/smith/caspt2/cuda/residual.cu)、归一化、向量投影、更新和重启。每步回传投影列和范数，CPU 求解小矩阵并传回权重。设备合并最终残差。在整块 Schur 工作区外还能保留 aibj 源项时，设备同时构造右端和恢复 aibj 振幅。否则这两项交给 CPU，迭代仍可使用 GPU。主机执行最终基底变换并构造有效哈密顿量。
- [Schur 消元](../../../src/smith/caspt2/cuda/schur.cuh)将正向和反向的自旋系数并入虚轨道交换。显存充足时计算一整块，受限时计算一对互为转置的虚轨道面板。第 2–5 组复用正向和伴随乘积的布局，第 6–7 组把迹并入活性指标的重排。三个阶段复用同一块临时空间。各并发态使用独立的 CUDA 流和 cuBLAS 句柄。

同样的 `gpu_residual` 和 `gpu_subspace` 开关还控制两项能量准备工作。两者可以分别回退。

- [四指标积分](../../../src/smith/moint.cc)在单进程、本地完整存储、单辅助块且外部列连续时合并第二次变换。设 Q 为辅助维度、P 为轨道对数。Q P² 至少为 2²⁹ 时尝试 [FP64 对称秩更新](../../../src/smith/caspt2/cuda/k2ext.cu)，写回完整的 SMITH 块及其转置。未启用 `gpu_df` 或 `reuse_df` 时，AO 到 MO 的两次变换由主机执行。设备因子已就绪时直接尝试 GPU Gram。
- [SS-SR 分母](../../../src/smith/denom.cc)的实数并行分支在 `xxh` 和 `xhh` 阶数至少为 512 时尝试 [cuSOLVER](../../../src/smith/caspt2/cuda/denominator.cu)。先对角化重叠矩阵 S，保留严格大于 `thresh_overlap` 的方向，白化后再对角化投影矩阵。若保留秩为零或某本征值距阈值不超过 64 ε max(1, ‖S‖F)，该任务用原始输入在主机重算。ε 为双精度机器精度。其余任务继续执行。无 cuSOLVER 时仍可单独使用其他 CUDA 路径。

正常模式下，CSF 行数乘以成对激发列数小于 2²⁰ 或单态向量短于 2²⁰ 个元素时，对应操作留在 CPU。设备选择沿用 `molecule.gpu.device`，独立归档作业使用首个可见设备。`gpu_device_mib` 默认为 0，表示根据当前空闲显存计算。每次申请最多使用当时空闲量的 80%，显式上限另按并发态组平分给子空间。该上限约束显式工作区，不含 CUDA 上下文和库开销。常驻路径把每组的子空间、系数、向量和最大收缩工作区合并计入预算。显存不足、尺寸不支持、异常、核验失败或超过最大步数时，丢弃当前态的常驻结果，从原右端重新走已有求解器，子空间仍可独立使用 GPU。没有 CUDA 时使用 CPU。逐步能量、Schur 或正交残差专项检查、带初始向量的求解及导数保持原流程。

## 核验与限制

将核验和性能分开运行。`gpu_verify=true` 会跳过部分小规模筛选并增加 CPU 全量对照。先查后端和预期覆盖数，再看失败数。没有进入相应分支时可能不输出该行。`checked=0` 不能证明通过了算子核验。

- **积分**。主机输入先与 CPU 独立构建的完整白化三角区比较。对同一白化输入，CPU 独立计算三个 Fock 矩阵，再用旋转后的系数重做两次变换并核验完整 K2ext。
- **源项和分母**。共享源项以第一根的原始完整路径为基准。两次本征分解分别重构对称矩阵，排除本征向量符号和简并空间旋转的影响。
- **迭代**。核验每态七个 Schur 右端扇区和回代振幅。单独开启子空间时由 CPU 推进。常驻模式每一步都将同一个归一化设备向量交给 CPU A1，核对七个完整 σ 扇区、三项投影、两个范数和每个扇区的三条更新向量。核验通过后用设备结果继续求解。

[复现与回归入口](../../../tools/gpu/research/caspt2/README.md)包含独立 CUDA 检查、四例归档基准、连续作业和低显存回退。当前单重态 CSF 路径使用预生成的稀疏激发表。

[多参考微扰生成器](../../../tools/sequant_pass/mrpt/README.md)与 [NEVPT2](../nevpt2/README.md) 共用无自旋正规序展开。离线检查覆盖 Gamma92 及源项、范数和残差三条队列。[富烯归档对照](../../../tools/gpu/research/nevpt2/README.md)中原始队列与 V2 的三态能量和能隙最大偏差均为 1.71×10⁻¹³ Eh。离线联合队列尚未接入生产迭代。

梯度、非绝热耦合及核响应仍用 CPU。此前的[噁唑导数实验](../../../tools/gpu/research/casscf/archive/oxazole.md)使用 [SA8-CAS(12,10) 输入](../../../examples/xms_opt/02_large_cas_efn_native_csf.json)和 [oxazole.sh](../../../tools/gpu/research/casscf/oxazole.sh)，`--energy` 仅测 CASSCF。详见[参数表](../../xms-opt/JSON_REFERENCE.md)和[验收规范](../VALIDATION.md)。
