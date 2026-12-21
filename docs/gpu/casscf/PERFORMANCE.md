# CASSCF 性能记录

## 从 RHF 到完全收敛的八例

[最新实验](../../../tools/gpu/research/casscf/stable/profiling/orbital-20261221/README.md)分列改前、关闭外推和开启外推三种计算。四苯乙烯开启外推后由 175 个宏步降到 82 个。关闭外推时，保留原始 DF 三角减少了主机内存占用，但压缩了设备端的缓存空间。用相同步数计时才能看到这项代价。

小体系应把首次库调用、RHF 和 CASSCF 分开看。[文献和数据对照](LITERATURE.md)解释了水的两批历史记录，也区分了整条动力学轨迹、单点能量和单次算子计时。

## 历史 CI 实验

在 [CI 优化实验](../../../tools/gpu/research/casscf/stable/profiling/README.md)中，用相同 CPU 对照分别测试两个 GPU 版本。以下是单张 RTX 3090 上三次独立运行的 CASSCF 阶段中位数。

| 体系 | 前后耗时 | 工作量变化 |
|---|---|---|
| 反式二苯乙烯 | 15.66 → 9.11 s | 宏步和微步均保持 61 和 529。Davidson 作用向量从 9319 减至 6130 |
| 11-顺式 RPSB6 | 46.08 → 34.54 s | 微步从 288 减至 287，作用向量从 1964 减至 1507 |

设备端重启改变了算法工作量。要估计单次算子的收益，另做固定输入回放。RPSB6 的两组正式 CPU 对照均通过[现行终值门限](../STATUS.md)。历史样本缺少可复核的程序记录，仍需独立验证性能。

- [显存复用和预条件](../../../tools/gpu/research/casscf/stable/profiling/residency/README.md)记录后续实验，比较时核对各自的基线版本。
- [半变换调度](../../../tools/gpu/research/casscf/stable/profiling/half/README.md)比较直接计算与缓存复用。
- [剖析工具](../../../tools/gpu/research/casscf/stable/profile_ci.py)分别检查工作量、求解器与时间。TPE 的短程剖析只覆盖第 0 至 2 宏步。
