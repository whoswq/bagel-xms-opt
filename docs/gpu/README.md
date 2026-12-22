# BAGEL 单卡 GPU 开发

当前可以从分子几何和基组出发，在一个 MPI 进程内完成闭壳层 DF-RHF 和单重态 DF-CASSCF 的能量计算。先查[功能与验证状态](STATUS.md)，再按问题选择入口。

| 开发任务 | 从哪里读 | 从哪里验证 |
|---|---|---|
| 研究准简并 Dyall 二阶与三阶微扰 | [论文和复算](../../papers/spin-scalar-dyall/README.md) · [理论与程序](../../tools/gpu/research/nevpt2/invariant/README.md) | [乙烯交点与扭转的 16 电子 FCI](../../tools/gpu/research/nevpt2/invariant/torsion/README.md) · [cc-pVDZ 交点对照](../../tools/gpu/research/nevpt2/invariant/torsion/ccpvdz/README.md) · [MR-CISD 核验](../../tools/gpu/research/nevpt2/invariant/torsion/ccpvdz/mrci/README.md) · [十个体系与导数](../../tools/gpu/research/nevpt2/invariant/cubic/README.md) |
| 构建第一个可运行版本 | [环境与开发流程](DEVELOPMENT.md) | [水分子 RHF](rhf/TESTING.md) |
| 修改三中心积分、白化或 J/K | [RHF](rhf/README.md) | [固定输入和能量对照](rhf/TESTING.md) |
| 修改 DF 交接、轨道优化或 CI | [CASSCF](casscf/README.md) | [算子、调度与八例基准](casscf/TESTING.md) |
| 评估微扰方法适配 | [CASPT2](caspt2/README.md) · [NEVPT2](nevpt2/README.md) | 先确认实际后端和 CPU 参考 |
| 判断某段实现能否删除 | [实现清单](IMPLEMENTATIONS.md) · [技术决策](DECISION.md) | [验证规范](VALIDATION.md) |

## 从输入追踪到结果

1. [任务入口](../../src/run_bagel.cc)读取 JSON。[RHF 任务检查](../../src/scf/hf/cuda/job.cc)决定输入是否满足单卡条件。普通输入走 CPU。
2. GPU 计算积分和 Fock 矩阵。根据配置，密度更新、DIIS 与对角化可在主机或设备完成。收敛后的轨道可交给 [active_guess](../../examples/active_guess/README.md)。
3. CASSCF 复用满足条件的 DF 缓冲区，或重新准备积分。主机控制宏迭代，设备加速张量收缩、CI 和轨道响应。日志中的实际选路决定该次运行覆盖了什么。
4. 在启用 SMITH 的构建中，CASSCF 后可以直接接 [XMS-CASPT2 能量](caspt2/README.md)。可用 `smith_opt.reuse_df` 复用设备上的白化 DF 积分，由 GPU 构造 Fock 并生成四指标积分。默认沿用主机 DF。单卡支持 CSF 密度矩阵、四指标积分的 Gram 乘积、实数大分母求解，以及单右端 A1 Schur 消元和迭代子空间。
5. 分开检查同一输入的算子、独立求解的收敛终值和耗时。短程跟踪只解释局部行为。

[完整参数与构建参考](REFERENCE.md)保留原有英文接口细节。研究报告和数值记录随[实验工具](../../tools/gpu/research/README.md)维护。下一项工作见[开发计划](ROADMAP.md)。
