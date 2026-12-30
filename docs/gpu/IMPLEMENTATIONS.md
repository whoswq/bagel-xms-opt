# 实现范围

## 闭壳层基态 CC

[DF-CCSD 和 DF-CCSD(T)](cc/FLOW.md)支持正则 RHF 后的全电子或冻核单点能量，限单进程 CPU 或单卡。CCSD 和 (T) 分别报告执行后端。CPU 采用 FP64，GPU 支持 `fp64`、`accurate` 和 `fast`。MO 三中心变换在主机完成。[专用八例及扩展输入](DEVELOPMENT.md#基态-ccsdt)独立于以下多参考流程。单卡支持驻留积分上的分组 (T) 与原始逐块算法。[分块 CCSD(T)](cc/FLOW.md#分块振幅与磁盘存储)支持文件映射、按需 DF 重建和双精度 CPU 或 CPU 与 GPU 协作计算。分块 CCSD 可将完整残差或粒子梯图放到设备上，三档均有 FP64 回退。分块 (T) 保留 FP64。没有开壳层 CC、解析导数或局域电子对近似。

## 基态 CC3

[闭壳层 DF-CC3](cc/CC3.md)支持正则 RHF 后的单点能量。CPU 和单卡都在每轮更新前将近似三激发贡献加入单双激发残差。支持全电子、冻核、批输入和三档 GPU 精度。要求稠密积分和振幅满足 LP64 限制，按可用空间分批计算三激发。显存不足时整段返回 CPU FP64。尚无分块磁盘存储或解析导数。[固定振幅和分子检查](DEVELOPMENT.md#基态-cc3)与性能测量分开进行。

## 单重态 EOM-CC3

[闭壳层 EOM-CC3](cc/EOM_CC3.md)支持实数正则 DF-RHF 上的单根、多根垂直激发能。CPU 与单卡共用频率相关的右本征方程和迭代预条件，按占据三元组消去三激发。单卡可按预算缓存基态中间量，按实测误差和耗时选择搜索精度。每根独立重算双精度残差，输出主导单激发分量。限稠密 LP64、三激发极点下方的实根。尚无左矢、跃迁矩和解析导数。[复现](DEVELOPMENT.md#eom-cc3)区分完整响应、模型步与终态验收。

## EOM-CCSD

[闭壳层 DF-EOM-EE-CCSD](cc/EOM.md)支持正则 RHF 后的单重态垂直激发能及激发态总能。单进程 CPU 与单卡共用解析 Jacobian 和非厄米 Davidson 求解器。支持单根和多根、稠密和分块积分、显存与主存分工。稠密存储超出预算时自动尝试分块。主机按无序轨道对存储 oovv 积分和 DIIS 历史，分块计算直接读压缩向量，复用 Jacobian 与投影工作区。单卡的两种混合精度档可用于搜索。末次用原始 FP64 算子复核。EOM 作业不使用磁盘卸载。未实现开壳层、其他自旋、IP、EA、SF、跃迁性质及导数。[回归输入](DEVELOPMENT.md#eom-ccsd)复用常规八例的分子与 RHF 条件。

## DF-RI-ADC(2)

[单重态 EE-ADC(2)](adc/FLOW.md)支持单进程、实正则 DF-RHF 参考、全电子或冻核的垂直激发能。返回 MP2 基态能、每根激发能、对应总能、单激发权重与完整残差。CPU 使用 FP64。单卡支持原生 FP64 和混合精度搜索，GPU 执行三中心变换、二阶中间量及折叠矩阵作用，主机负责 Davidson 投影。仅求最低双激发极点以下、有单激发投影的根。未实现开壳层、三重态、ADC(2)-x、IP、EA、跃迁性质及导数。[基准](DEVELOPMENT.md#df-ri-adc2)使用常规八例的分子、HF 与冻核条件。

## 七条计算流程

从仓库根目录运行 `python3 -m tools.gpu.bench prepare --backend gpu --cases fulvene --method casscf --tasks energy gradient` 生成输入。换成 `run` 会实际计算。常规多参考任务需要匹配的 CSF 表，XMS 需要启用 SMITH。能量计算在容量受限时可使用[无全表的压缩 GUGA](casscf/CI.md#压缩-guga-与容量拒绝)。三档由 `--precision` 选择，默认 `fast`，另有 `accurate` 和原生双精度 `fp64`。常规八例以 RHF 开始，[Li₃ 双重态](DEVELOPMENT.md#li3-双重态基准)以 ROHF 开始。两种自旋共用 AVAS、二阶 SA-CASSCF、SS-SR XMS-CASPT2 及解析响应。

| 任务 | `--method` | `--tasks` | 执行范围 |
| --- | --- | --- | --- |
| HF 能量 | `rhf` 或 `rohf` | `energy` | HF 结束即返回，跳过选轨 |
| SA-CASSCF 能量 | `casscf` | `energy` | 优化共同轨道和 CI 根 |
| SA-CASSCF 能量与梯度 | `casscf` | `energy gradient` | 优化参考态，求指定态的 Z 响应与梯度 |
| SA-CASSCF 能量、梯度与耦合 | `casscf` | `energy gradient nac` | 共用一次优化，依序处理梯度和跃迁响应 |
| XMS-CASPT2 能量 | `xms-caspt2` | `energy` | CASSCF 后运行独立的 SMITH 能量任务 |
| XMS-CASPT2 能量与梯度 | `xms-caspt2` | `energy gradient` | 内嵌参考态与微扰求解，单目标 λ、Y 和 Z |
| XMS-CASPT2 能量、梯度与耦合 | `xms-caspt2` | `energy gradient nac` | 共用参考态和 T，按预算合批或逐目标求解 |

能量任务在 `run.log` 中分别读取 `RHF_RESULT` 或 `ROHF_RESULT`、`CAS_RESULT` 和 `CASPT2_ENERGY_FULLPREC`。[标准导数任务](../../examples/gpu/PARAMETERS.md)额外导出全部态能量 `ENERGY.out`、第 1 态梯度 `FORCE_1.out`，联合任务还导出 第 0 态到第 1 态 的完整耦合 `NACME_0_1.out`。每个原子一行，三列依次为 x、y、z。导出值保留十位小数，[数值对照](DEVELOPMENT.md#七条流程的回归)使用日志中的 `CAS_SPECTRUM` 和 `CAS_DERIVATIVE`。

## 各模块的执行范围

| 模块 | CPU | 单卡覆盖 | 实现入口 |
| --- | --- | --- | --- |
| 密度拟合 | 支持 | 分子球谐主基至 g，辅助基至 i，覆盖单电子积分、度量、三中心积分、白化和压缩 | [DF 与核验范围](rhf/DF.md#角动量范围与核验) |
| RHF | 支持 | 闭壳层，J/K 及可选驻留 SCF | [RHF](rhf/FLOW.md) |
| ROHF、UHF | 支持 | 均可独立单点，ROHF 还可接双重态选轨。三档驻留 SCF、共用 J、分自旋 K、GPU DIIS 和轨道更新 | [开壳层 HF](rhf/FLOW.md#开壳层-rohf-与-uhf) · [Li₃](../../examples/gpu/li3/rohf.json) |
| AVAS | 支持 | 主机选轨，复用 RHF 或 ROHF 数据，保留单占轨道 | [选轨](active_guess/FLOW.md) |
| CASSCF | 支持 | 实数单重态与双重态能量的二阶优化，[批处理或逐态 CI](casscf/CI.md)、密度和轨道作用 | [CASSCF](casscf/FLOW.md) |
| XMS-CASPT2 | 需 SMITH | 实数 DF、逐态缓存及分块 RDM、分母、单重态和双重态的 SS-SR 能量求解、λ 源项正交化及顺序回变换、V2 密度与 CI 导数共享乘积、分行与跨目标 CSF 投影。MS-MR 单点逐根求能，单卡可计算联合分母、正交变换、Schur 消元和两列常驻迭代，设备重建并核验原方程，按需求精，资源不足时可单独回退到主机生成队列 | [CASPT2](caspt2/FLOW.md)、[两种内收缩](caspt2/AMPLITUDES.md#参考态与内收缩) |
| 解析梯度与导数耦合 | 支持 | 单重态和双重态的 Y 密度、[T、λ、Z 分阶段显存预算](common/MEMORY.md#xms-联合导数的显存预算)、Z 的 DF 预收缩、批处理或逐态压缩图 CSF 作用、球谐三中心积分导数和收缩 | [参考态](casscf/RESPONSE.md) · [微扰](caspt2/RESPONSE.md) |
| SC-NEVPT2 | 支持 | 逐态投影、Gram 及五个外部扇区 | [NEVPT2](nevpt2/FLOW.md) |
| SA-DSRG-MRPT2c | 独立研究程序 | 等权单重态 CSF、DF、八扇区有效矩阵。能量用主机或单卡，单卡可选 Ozaki II 20 模。解析核梯度、模型态耦合和一阶外部连接支持主机和单卡 FP64。可选指定态或全部态对。设备支持单电子与 DF 积分导数、紧凑伴随、直接分解或投影 CSF 迭代，显存受限时分批响应或重算积分面板 | [能量](dsrg/FLOW.md) · [解析响应](dsrg/RESPONSE.md) |
| MR-ACPF、MR-AQCC | 独立研究程序 | 逐态全 CAS 参考，非收缩单重态 CSF，CPU 或单卡 FP64、混合精度，逐根检验驻点方程。仅能量 | [两种泛函](mrci/FLOW.md#逐态非收缩-mr-acpf-与-mr-aqcc) |
| 内收缩 MRCI | 需 SMITH | 可加速前置参考态，MRCI 仍在主机 | [MRCI](mrci/FLOW.md) |
| 非收缩 MR-CISD | 独立研究程序 | 实数单重态 CSF，主机 GUGA 图，单卡或 CPU 直接作用、精确对角和分块 Davidson。可在 RAM 压缩非目标方向的移位像，分解大空穴块，复用 Ozaki II 编码并在 CAS 本征基预条件。构图时使用稀疏生成元乘积。支持合并 FP32 收缩、主机缓存 CAS 边界因子、粗搜与精化阶段的设备常驻投影修正、Ozaki II 快速调优和整组物理验收。逐根直接复验默认使用原生 FP64。支持全 CAS 权重的 Davidson +Q 和共同 Dyall 二阶核对 | [直接求解](mrci/FLOW.md#非收缩-mr-cisd) · [主机保存向量](mrci/FLOW.md#主机保存-davidson-向量的单卡求解) |

[精度配置](common/PRECISION.md)统一使用 `fast`、`accurate` 或 `fp64`。实际后端以本次日志为准。[两个大空间算例](../../examples/gpu/PARAMETERS.md#dz14)都使用同一个可执行程序。压缩参考只支持单进程快速档能量，无法交给解析导数、归档或动力学。
