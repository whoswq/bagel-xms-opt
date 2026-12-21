# 从 TeraChem 的 GPU CASSCF 看 BAGEL 的耗时

2026-12-21。对照对象为单卡、闭壳层 RHF 起步的态平均 DF-CASSCF 能量计算。**大体系优先同时检查每次轨道响应的代价和求解器需要多少次响应。小体系先拆开 RHF、CASSCF 和进程总时间。** 同一项优化在这三种计时下可能得出不同结论。

## Martínez 团队怎样降低每步成本

[Wang 等，JCTC 2026](https://doi.org/10.1021/acs.jctc.5c02079) 在 TeraChem 的 [AO 表述](https://doi.org/10.1063/1.4921956) 中用密度拟合（DF）替代四中心积分直算。论文报告单卡光动力学轨迹整体加速 3–30 倍。水杨醛亚胺激发能与直算参考相差约 10 微 Hartree 以内。前者含多次能量和导数计算，后者衡量 DF 近似。BAGEL 两端已经使用相同的 DF 模型，项目要测的是新版相对旧版的速度，以及 CPU 与 GPU 的数值一致性。

以下章节和图号来自 [ChemRxiv 正文](https://doi.org/10.26434/chemrxiv-2025-nd968) 和[配套补充材料](https://chemrxiv.org/engage/api-gateway/chemrxiv/assets/orp/resource/item/693eb447bc44e47cf4af2277/original/supporting-information-complete-active-space-self-consistent-field-with-gpu-accelerated-density-fitting.pdf)。单点默认使用单张 A100 40 GB。

- **初始化一次，反复收缩。** 每个几何点求辅助度量的逆平方根，按 AO 壳对筛选三中心积分，白化后驻留显存。库仑项先把密度投到辅助空间，再投回 AO 对。交换项按辅助指标分块，用两组窄矩阵代替完整密度（算法 S1–S4）。
- **交换项利用密度的秩。** 若 $D=C_L C_R^{\mathsf T}$，令 $B^P$ 为第 $P$ 个白化的 AO 矩阵，则 $K=\sum_P(B^P C_L)(B^P C_R)^{\mathsf T}$。活性一阶密度半正定，可共享两侧因子。响应密度即使对称也可能有负特征值，作者用 SVD 构造不同的左右因子（第 2 节、图 1）。成本主要随辅助函数数、AO 数的平方和因子列数的乘积增长。
- **压缩存储和稠密计算可以并用。** 第 3.3 节的早期测试中，筛选后约剩 10% 非零项，分块解压再用 cuBLAS 的交换构造仍比自写 CSR 收缩快约 2 倍。作者将差异归因于不规则访存。这个比例只适用于该项对照。
- **核对计时范围。** 图 4 测了 25 个水杨醛亚胺几何的 SA2-CAS(2,2) 单宏步。仅含轨道变量的增广 Hessian 法还要做大量线性代数，DF 的收益低于近似二阶法。图 6 提到的新瓶颈是核梯度计算中的库仑导数，当前能量基准没有这一步。

[Fales 与 Martínez，JCP 2020](https://doi.org/10.1063/5.0005155) 处理的是另一种瓶颈。Davidson 迭代使用自旋适配的组态函数（CSF）缩短向量，计算哈密顿量作用和密度矩阵时切换到行列式，按单占轨道数分块变换。[表 III、图 4](https://www.osti.gov/servlets/purl/1633197) 的 V100 双精度试验中，双向变换合计约为一次哈密顿量作用成本的 15%。乙烯 HF-CAS(16,16)-CI/6-31G 的广义本征问题从自旋惩罚行列式的约 1954 秒降至约 956 秒。

BAGEL 已在 CSF 空间迭代，[隐式算子](../../../src/multi/casscf/cuda/ci/sigma.cuh)直接用 CSF 激发连接，把多根合成一次矩阵乘。评估新表示时还要计入双向变换、正交化、重启与独立残差复核。

## Song 的哪些工作可以借鉴

可核对的近期 SA-CASSCF 论文主要研究极化嵌入。Song 在 [2022 年 PCM 论文](https://doi.org/10.1063/5.0085855)的[第 II 节和表 I](https://escholarship.org/uc/item/6ts400vj)把新增计算写成七类已有算子，包括两个势、三类核导数、两个 CI 向量之间的一阶密度和单电子算子对 CI 向量的作用。通过更新有效单电子积分，原有轨道优化程序仍可复用。图 1 对卟啉系列报告加入 PCM 后额外耗时小于 15%，比较的是第一次能量迭代及基态核梯度。

[2023 年 AMOEBA 水模型论文](https://doi.org/10.1063/5.0131689)的[图 1 及讨论](https://escholarship.org/uc/item/7019q33j)指出，环境扩大后反复求解诱导偶极线性方程变得昂贵。单测更快的 OpenMM CUDA 求解器因与 TeraChem 争用 GPU 资源而未用于该工作。[Song 与 Wang，2024](https://doi.org/10.1021/acs.jctc.4c00623)进一步处理蛋白质环境的极化场与跨共价键边界。对本项目，最直接的启发是把算子的调用次数、缓存占用和整次求解耗时一起记录。

[Song 与 Martínez 的 GPU 张量超收缩](https://doi.org/10.1063/1.4948438)面向 SOS-MP2。[TeraChem 的实现说明](https://doi.org/10.1063/5.0007615)介绍了将邻近格点和基函数对放在同一空间块并连续存储的做法。可在现有筛选后重排工作块，测能否减少空载线程。引入新格点近似或加大筛选阈值会改变数值问题。[Song 的支持子空间分解](https://doi.org/10.1063/5.0192478)用于 XMS-CASPT2，当前基准在进入微扰计算前结束。

## 项目中优先测什么

下表取自[显存复用实验](../../../tools/gpu/research/casscf/stable/profiling/residency/performance.json)中优化版的三个独立样本。设 CASSCF 用时为 $T$、CI 与 RDM 计时为 $F$。若只优化 $F$ 且保持其他工作量不变，即使把它降至零，估计加速上限也只有 $T/(T-F)$。[各阶段](../../../tools/gpu/research/casscf/stable/profiling/residency/acceptance/results.json)分别取中位数，表中只列部分阶段，单位为秒。估算仅用于选择优化方向。

| 体系 | CASSCF | 积分变换 | 微迭代 | CI 与 RDM | 只消除 CI 与 RDM 的估计上限 |
|---|---:|---:|---:|---:|---:|
| 反式二苯乙烯 | 8.82 | 0.968 | 3.077 | 2.918 | 1.49 倍 |
| 萘 | 2.52 | 0.513 | 0.791 | 0.214 | 1.09 倍 |
| 11-顺式 RPSB6 | 30.45 | 3.084 | 8.505 | 13.109 | 1.76 倍 |

四苯乙烯另取[更早的八例复核数据](../../../tools/gpu/research/casscf/stable/recheck-20261221-1e-9/results.json)。三次完整计算的 CASSCF 中位数为 358.38 秒，其中微迭代 196.292 秒，积分变换 86.433 秒，分母构造 37.737 秒，CI 与 RDM 13.253 秒。即使单独把微迭代时间减半，估计整体也只快 1.38 倍。减少宏步数有机会同时降低这四项成本。

1. [轨道 Hessian 作用](../../../src/multi/casscf/cuda/orbital/hessian.cuh)直接构造闭壳层和活性轨道的试探列。[驻留 DF](../../../src/multi/casscf/cuda/resident.cuh)已有占据半变换与宏步内不变的权重，重新形成 AO 密度再做 SVD 会增加分解成本。先在固定输入下分解 `CUDA_CAS_PROFILE` 的半变换、两次收缩、投影和重排时间，再比较完整求解的微步、拒绝步和哈密顿量作用向量数。
2. 四苯乙烯的[历史积分核验](../STATUS.md)有三次超限。[活性积分检查](../../../src/multi/casscf/cuda/df/raw_methods.cuh)失败会阻止延迟回传，[主机路径](../../../src/ci/fci/mofile.cc)随后可用原始半变换重算。单份双精度半变换为 $2876\times10\times778\times8$ 字节，约 179 MB。先复核完整四指标张量，再从传输计数确认实际节省。短程宏步不能外推到完整收敛。
3. 水的[八例旧记录](../../../tools/gpu/research/casscf/stable/recheck-20261221-1e-9/timing.csv)和[重建回归](../../../tools/gpu/research/casscf/stable/water-20261221/timing.csv)各有一份 CPU 参考和五份 GPU 运行，均为四线程。下表每格按 CPU / GPU 排列，单位为秒。

| 水 SA5-CAS(8,8) | RHF | CASSCF | 全进程 |
|---|---:|---:|---:|
| 八例旧记录 | 0.06 / 0.94 | 0.81 / 0.44 | 1.28 / 2.01 |
| 重建回归 | 0.09 / 0.53 | 1.14 / 0.35 | 1.66 / 1.34 |

两批都是 CASSCF 更快、RHF 更慢。旧记录中单是 RHF 多出的 0.88 秒，就超过 CASSCF 节省的 0.37 秒。两批全进程的胜负相反，不能据此把差异归给某一次代码修改。[启动入口](../../../src/run_bagel.cc)已有 CUDA 上下文与 MPI 初始化重叠的安排，仍需单独计时首次库调用、积分准备和每轮计算。连续几何可以借鉴 [Cruzeiro 等的常驻服务](https://doi.org/10.1063/5.0130886)，其[表 1](https://chemrxiv.org/engage/api-gateway/chemrxiv/assets/orp/resource/item/634c753ca2c790708b499919/original/tera-chem-protocol-buffers-tcpb-accelerating-qm-and-qm-mm-simulations-with-a-client-server-model.pdf)的加速来自 B3LYP/def2-SVP QM/MM 多步计算，需与独立进程的单点计时分列。

## 本轮验证

[八例对照](../../../tools/gpu/research/casscf/stable/profiling/orbital-20261221/README.md)从相同输入独立收敛。四苯乙烯的微迭代从 2,456 次减至 1,206 次，RPSB6 从 287 次减至 132 次。两者的 CASSCF 阶段分别加速 2.01 和 1.96 倍。水在本轮复测中的 CASSCF 中位数保持在 0.35 秒，整程由 1.35 秒降到 1.12 秒。文献中的算子复用思路有助于定位瓶颈。轨道外推和小矩阵的实现是本项目独立测试的方案。

按[测试步骤](TESTING.md)在同一输入上重建基线和候选版。[验收规范](../VALIDATION.md)分别检查独立收敛的 RHF、各态与两两能隙，固定输入算子使用完整范数。保留所有失败、回退和轨迹差异记录。
