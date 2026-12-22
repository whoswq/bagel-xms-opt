# 态平均 DF-CASSCF

CPU 轨道优化支持有闭壳层但无虚轨道的参考。常规二阶优化只保留闭壳层与活性空间之间的旋转，末步跳过空虚轨道块的对角化。[NH₃ 的 SA2(6,6) 和回归测试](../../../tools/gpu/research/nevpt2/invariant/cubic/README.md#扩大活性空间)覆盖这条路径。该边界尚未验证 CUDA 优化、梯度和 NAC。

当前重点是单卡单重态能量计算。可以在同一输入中从 RHF 直接进入 CASSCF，也可以加载统一轨道参考，单独研究 CASSCF。两条路线回答的问题不同。

| 问题 | 入口 |
|---|---|
| 从分子输入如何进入轨道和 CI 优化 | [架构与交接](ARCHITECTURE.md) |
| 算子、调度和内存由谁维护 | [实现索引](IMPLEMENTATION.md) · [接口细节](INTERNALS.md) |
| 如何从水分子开始跑基准 | [测试](TESTING.md) |
| 不用轨道外推，哪些改动能减少时间和显存 | [投影压缩、Davidson 复用、门限、隐式作用核、Ozaki II 与 DF 分块](../../../tools/gpu/research/casscf/guga/trials/README.md) |
| 原 CSF 和 GUGA 如何按显存及工作量切换 | [六例 GPU 独立对照、预算测试与诊断选择器](../../../tools/gpu/research/casscf/guga/choice/README.md) |
| CAS(8,8) 至 CAS(12,12) 的 CI 能节省多少显存 | [GUGA、原表打包与显式 H 装配对照](../../../tools/gpu/research/casscf/guga/README.md) |
| GUGA 如何减少乘加，Ozaki II 适合哪种乘法 | [隐式 CI、索引和 RDM 的三例对照](../../../tools/gpu/research/casscf/guga/OPTIMIZATION.md) |
| 单张 24 GiB 卡能否算到五态 CAS(16,16) 收敛 | [DPP 二聚体的连续 CASSCF、独立复核和常驻求解器测试](../../../tools/gpu/research/casscf/guga/dpp16/FULL.md) |
| 单卡 SA5-CAS(16,16) 的容量和迭代代价 | [未取代 DPP 平行二聚体、按行分块与受限主机缓存](../../../tools/gpu/research/casscf/guga/dpp16/README.md) |
| 单张 24 GiB 卡能否容纳 SA3-CAS(14,14) | [反式二苯乙烯的基准控制与 AVAS 选轨](../../../tools/gpu/research/casscf/guga/avas14/README.md) · [逐态工作区](../../../tools/gpu/research/casscf/guga/wide/README.md) |
| Martínez 和 Song 的哪些方法适用于当前程序 | [论文、算子和分阶段计时对照](LITERATURE.md) |
| 哪些改动有实测依据 | [性能记录](PERFORMANCE.md) |
| 轨道分母上传与后续微扰计算节省了多少时间 | [三例分母对照和独立的 XMS-CASPT2 计时](../../../tools/gpu/research/caspt2/BASELINE.md) |
| 初态、白化或态序改变怎么办 | [研究记录与数据索引](../../../tools/gpu/research/casscf/README.md) |

完整流程的当前结论见[状态](../STATUS.md)。只验证某次 Hessian 作用或少数宏步时，报告中须注明范围。
