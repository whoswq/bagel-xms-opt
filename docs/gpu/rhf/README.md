# DF-RHF

从 `molecule.gpu.enabled` 开始。未请求 GPU 的输入沿用原有 CPU 路径。当前单卡入口面向闭壳层、非磁性、球谐主基组和拟合基组的 DF-RHF。CPU 构建遇到显式 CUDA 请求会报错。

- [架构](ARCHITECTURE.md)说明哪一端持有密度、积分和收敛状态。
- [实现](IMPLEMENTATION.md)按任务列出源码位置及修改约束。
- [测试](TESTING.md)提供水分子最小命令，并说明如何检查白化误差。
- [性能](PERFORMANCE.md)列出已有测量、对照条件与待查问题。

先读[参数参考](../REFERENCE.md#pipelined-df-rhf)选择模式。需要向下游传递轨道和积分时，继续看 [CASSCF 交接](../casscf/ARCHITECTURE.md)。
