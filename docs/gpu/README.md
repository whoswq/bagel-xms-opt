# BAGEL 单卡开发

| 任务 | 入口 |
| --- | --- |
| 计算闭壳层基态 CC3 | [三激发反馈与单卡实现](cc/CC3.md) · [与 CCSD(T) 同输入比较](DEVELOPMENT.md#基态-cc3) |
| 计算闭壳层基态 CCSD 与 CCSD(T) | [方程生成、分块和三档精度](cc/FLOW.md) · [八例基线](BENCHMARK.md#基态-ccsdt-第一版) · [纯 CCSD、硝基苯与小体系批处理](DEVELOPMENT.md#基态-ccsdt) · [大体系存储](cc/FLOW.md#分块振幅与磁盘存储) |
| 计算闭壳层单重态 EOM-CC3 | [频率相关响应与逐根复核](cc/EOM_CC3.md) · [水的单根与多根](DEVELOPMENT.md#eom-cc3) |
| 计算闭壳层单重态 EOM-CCSD | [单根和多根、解析 Jacobian 与主存分工](cc/EOM.md) · [CPU 与单卡复现](DEVELOPMENT.md#eom-ccsd) |
| 计算 DF-RI-ADC(2) 单重态垂直激发 | [折叠方程、GPU 交接和残差](adc/FLOW.md) · [从几何运行与独立核验](DEVELOPMENT.md#df-ri-adc2) |
| 选择 HF、SA-CASSCF、XMS 的能量和导数任务 | [七条计算流程](IMPLEMENTATIONS.md#七条计算流程) · [三档回归](DEVELOPMENT.md#七条流程的回归) |
| 计算双重态能量、梯度和耦合 | [Li₃ SA2-CAS(3,12)](../../examples/gpu/li3_sa2/input.json) · [制表与运行](DEVELOPMENT.md#li3-双重态基准) · [两扇区振幅](caspt2/AMPLITUDES.md#全部双占轨道冻结时的振幅) |
| 复核自由基 XMS 结果 | [C₅H₅· 联合导数](BENCHMARK.md#环戊二烯基自由基) · [三苯甲基能量，仅按需单测](BENCHMARK.md#三苯甲基自由基) · [cuBLAS 整数乘法异常](BENCHMARK.md#cublas-批量整数乘法异常) |
| 计算开壳层单点能 | [ROHF 与 UHF](rhf/FLOW.md#开壳层-rohf-与-uhf) · [Li₃ 双重态对照](DEVELOPMENT.md#li3-开壳层单点) · [UHF 三档结果](BENCHMARK.md#li3-的-df-uhf-单点) |
| 计算非收缩 MR-CISD +Q | [单卡入口、参考制备与示例](mrci/FLOW.md#csf-输入和复现) · [单卡 MR-CISD +Q](mrci/FLOW.md#主机保存-davidson-向量的单卡求解) · [逐态配对与差异分解](nevpt2/FLOW.md#与非收缩基准比较) |
| 从同一份 CSF 参考比较相关能 | [逐态 MR-ACPF、MR-AQCC 与泛函生成器](mrci/FLOW.md#逐态非收缩-mr-acpf-与-mr-aqcc) · [SA-DSRG-MRPT2c 与收缩生成器](dsrg/FLOW.md) |
| 计算 SA-DSRG-MRPT2c 的核梯度和态间耦合 | [GPU 解析响应、显存与简并约定](dsrg/RESPONSE.md) · [选择目标](dsrg/RESPONSE.md#指定终态和根对) · [投影 CSF 迭代](dsrg/RESPONSE.md#大活性空间的投影响应) |
| 查阅已确认的性能、工作量和精度 | [标准结果](BENCHMARK.md) |
| 比较 CASSCF 的 CPU 8 核与单卡 | [已确认的九例](BENCHMARK.md#从几何到-casscf) · [重测与核验](DEVELOPMENT.md#重测独立-casscf) |
| 核对 fast 纯能量测量与容量边界 | [待确认的 XMS 测量](BENCHMARK.md#xms-caspt2-纯能量2026-12-24) · [压缩图启用和拒绝条件](casscf/CI.md#压缩-guga-与容量拒绝) |
| 选择体系和计算条件 | [参数与输入](../../examples/gpu/PARAMETERS.md) · [机器可读清单](../../examples/gpu/suite.json) |
| 编译、运行、复现、比较数值 | [开发规范](DEVELOPMENT.md) |
| 核对实现范围和技术取舍 | [实现概览](IMPLEMENTATIONS.md) · [技术决策](DECISION.md) |
| 理解公共机制 | [配置与调度](common/DISPATCH.md) · [内存](common/MEMORY.md) · [计算精度](common/PRECISION.md) |
| 从几何生成参考态 | [RHF](rhf/FLOW.md) · [DF](rhf/DF.md) · [AVAS](active_guess/FLOW.md) · [CASSCF](casscf/FLOW.md) |
| 跟踪多参考计算 | [XMS-CASPT2](caspt2/FLOW.md) · [SC-NEVPT2](nevpt2/FLOW.md) · [MRCI](mrci/FLOW.md) |
| 比较 XMS 的 SS-SR 与 MS-MR 能量 | [程序、输入和诊断](caspt2/FLOW.md#比较两种内收缩的能量) · [MS-MR 常驻求解与核验](caspt2/AMPLITUDES.md#ms-mr-的单卡路径) · [同一份七态参考的重启示例](../../examples/active_guess/README.md#用同一份参考比较两种内收缩) |
| 跟踪解析导数 | [CASSCF 响应](casscf/RESPONSE.md) · [XMS 响应](caspt2/RESPONSE.md) |

## 维护约定

算法、源文件、调用关系和回退条件写入对应方法页。改变程序行为时同步修改该页，将足以影响后续选型的成功和失败尝试记入技术决策。实现概览仅列支持范围。

计算参数以单份基础输入和清单为准，比较规则只在开发规范定义。标准结果只展示项目负责人最近确认的一组测量。新报告先保存在本地，确认后再替换对应结果。独立 CASSCF 基准按整批更新，不保留历史表或另存旧版。历史性能、失败记录、参数扫描、逐次日志、分析、论文和工作计划留在本地。不要另建 STATUS、ROADMAP 或临时性能总结。
