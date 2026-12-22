# 态平均 DF-CASSCF

CPU 轨道优化支持有闭壳层但无虚轨道的参考。常规二阶优化只保留闭壳层与活性空间之间的旋转，末步跳过空虚轨道块的对角化。[NH₃ 的 SA2(6,6) 和回归测试](../../../tools/gpu/research/nevpt2/invariant/cubic/README.md#扩大活性空间)覆盖这条路径。该边界尚未验证 CUDA 优化、梯度和 NAC。

当前重点是单卡单重态能量计算。可以在同一输入中从 RHF 直接进入 CASSCF，也可以加载统一轨道参考，单独研究 CASSCF。两条路线回答的问题不同。

| 问题 | 入口 |
|---|---|
| 从分子输入如何进入轨道和 CI 优化 | [架构与交接](ARCHITECTURE.md) |
| 算子、调度和内存由谁维护 | [实现索引](IMPLEMENTATION.md) · [接口细节](INTERNALS.md) |
| 如何从水分子开始跑基准 | [测试](TESTING.md) |
| Martínez 和 Song 的哪些方法适用于当前程序 | [论文、算子和分阶段计时对照](LITERATURE.md) |
| 哪些改动有实测依据 | [性能记录](PERFORMANCE.md) |
| 轨道分母上传与后续微扰计算节省了多少时间 | [三例分母对照和独立的 XMS-CASPT2 计时](../../../tools/gpu/research/caspt2/BASELINE.md) |
| 初态、白化或态序改变怎么办 | [研究记录与数据索引](../../../tools/gpu/research/casscf/README.md) |

完整流程的当前结论见[状态](../STATUS.md)。只验证某次 Hessian 作用或少数宏步时，报告中须注明范围。
