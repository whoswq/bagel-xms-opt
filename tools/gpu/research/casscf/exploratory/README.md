# CASSCF 选轨、收敛与容量诊断

正式输入、收敛阈值和性能结果统一见[单卡基准](../stable/README.md)。这里的诊断各有独立输入和计算范围。

- [激发态归属与文献依据](literature.md)汇总几何、基组、活性轨道与跃迁性质的证据。
- [环氧乙烷的活性轨道](oxirane_selection/README.md)和[萘的跃迁密度](literature.md#萘-sa3-的收敛轨道和跃迁密度)使用固定轨道重解 CI。轨道快照使用 [FP64 诊断驱动](high_precision/README.md)。
- [容量分析](scale/README.md)核算单重态 CSF 表、CI 和 RDM 工作区，记录二苯乙烯 CAS(14,14) 回退主机的原因。
- [Ozaki II 算子实验](ozaki/README.md)核查固定输入上的数值误差。
- [TPE 收敛诊断](convergence.py)从日志提取[逐步残差](convergence/trace.csv)及[首次达到各阈值的步数](convergence/crossings.json)。首次越过阈值不能代替完整收敛检查。
