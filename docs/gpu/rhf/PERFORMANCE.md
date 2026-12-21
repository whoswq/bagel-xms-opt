# DF-RHF 性能记录

[融合实验](../../../tools/gpu/research/rhf_fusion.md)使用 TPE 单体，778 个 AO、2876 个辅助函数。单张 RTX 3090，12 个主机线程，每版三次交错启动，各 30 轮收敛。

| 指标 | 融合前 | 融合后 |
|---|---:|---:|
| 进程墙钟中位数 | 9.381 s | 7.468 s |
| 31 次 J/K 合计 | 4.373 s | 2.759 s |
| 程序跟踪的分配峰值 | 18.07 GiB | 14.27 GiB |

该测量比较两个 GPU 版本，不能据此推断相对 CPU 的加速或精度。峰值仅覆盖被跟踪的分配。详细记录见[逐次数据](../../../tools/gpu/research/rhf_fusion.json)。

后续评估应分别记录积分生成、白化、每轮 J/K、对角化和主机传输。对照[原生 FP64 和 Ozaki II](../../../tools/gpu/research/rhf_ozaki2.md)以及[精度研究](../../../tools/gpu/research/rhf_precision.md)时，保持几何、基组、阈值和初始密度一致。端到端的现存差异见[状态](../STATUS.md)。
