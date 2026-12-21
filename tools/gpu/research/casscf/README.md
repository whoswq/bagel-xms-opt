# CASSCF 研究、数据与程序

[单卡性能基准](stable/README.md)统一维护八个体系，包括顺式 RPSB6 的 SA3-CAS(12,12)/cc-pVDZ 输入。基准列出收敛条件，分别核对 RHF 总能量、各态终值和两两能隙。选轨依据和态归属见[文献与轨道分析](exploratory/literature.md)。

**[TPE 的态平均 CASSCF 为什么会收敛到不同的解](research.md)** 是本项研究的主报告。它用 [DF-RHF 精度实验](../rhf_precision.md)导出的轨道构造初态，分别检查积分精度、优化分支和态平均模型。对目前测试的合成构型，SA3 减弱了两份相近 RHF 初态带来的分歧。换用较远初态仍有多解，增加两条活性轨道也改变了参与平均的态。TPE 的活性空间大小、轨道组成和平均态数仍需[交叉检验](research.md#下一步怎样检验-tpe-的活性空间和平均态数)。

| 要查的内容 | 入口 |
|---|---|
| 能量、收敛、耗时与逐项验收 | [数据说明及复核](data/README.md) · [24 次运行](data/runs.csv) · [23 组对照](data/comparisons.csv) · [9 组曲率](data/curvature.csv) |
| 初态、白化和波函数 | [ABCD 设计](abcd/README.md) · [态重叠](abcd/overlap.md) · [分子对称性和局部曲率](stability/README.md) |
| 优化前后和独立流程 | [固定轨道起点与步数](fast/README.md) · [独立 RHF 与积分交接](spectral/README.md) |
| 态平均与轨道选择 | [SA2、SA3 与两套活性空间](sa3/README.md) · [交互图](sa3/overlap.html) · [快照复算](sa3/reproduce.md) |
| 工程实现 | [CUDA 模块](../../../../docs/gpu/casscf/INTERNALS.md) · [运行指南](../../../../docs/gpu/REFERENCE.md#pipelined-rhf-followed-by-casscf) · [诊断程序构建](../build.sh) |

## 选择对照

| 问题 | 工具 | 比较范围 |
|---|---|---|
| 独立运行能否达到相同能量，时间花在哪里 | [统一性能基准](stable/README.md)和[分段探针](energy_stages.py) | 正式计时与同步分段诊断分别统计 |
| 从同一份 RHF 存档出发，CASSCF 如何表现 | [full_inputs.py](full_inputs.py)、[full_run.sh](full_run.sh) 和 [full_summary.py](full_summary.py) | 先生成 CPU 轨道，再比较两个后端的初始系数、各态及两两能隙 |
| 只改一个算子后，迭代耗时和轨迹是否变化 | [short_probe.py](short_probe.py)、[iteration.py](iteration.py) 和 [summary.py](summary.py) | 固定宏步数，核对微步、CI 步数、残差和能量 |
| 如何检查噁唑的梯度和非绝热耦合 | [oxazole.sh](oxazole.sh)、[oxazole_energy.py](oxazole_energy.py) 和 [oxazole.py](oxazole.py) | 默认流程包括 XMS-CASPT2 梯度和 NAC，`--energy` 单独运行 CASSCF |

收敛后的 RHF 总能量、各态能量和每对能隙分别按 [项目精度规则](../../../../docs/gpu/REFERENCE.md#accuracy-criteria)验收。中间步偏差只用于诊断。若轨道优化到达不同的解，应同时报告能量差、迭代数和初态，避免把两条轨迹的用时比解释为相同工作的加速比。

## 诊断程序

[诊断输入](diagnostic_inputs.json)保留 TPE 合成单体的 `ta.input`、CPU 轨道校验值及噁唑的 `ox.input`。它们供独立算子与初态研究使用。[TPE 的 CPU 精修](sa3/cpu/README.md)比较不同终止条件。[选轨与容量分析](exploratory/README.md)列出其余独立试验。

构建诊断程序时可用 [build.sh](../build.sh) 将指定探针链接到已完成的 CUDA 构建。将探针输出、CSF 表、轨道存档、二进制和性能轨迹保存在独立工作目录。同步计时会改变操作的重叠程度，端到端时间取正式程序的进程墙钟。

## 算子与调度检查

从仓库根目录执行 `python3 -B tools/gpu/test_gpu.py`，无需 GPU 即可检查输入、精度验收、探针生成和 [CPU 端调度决策](checks/check_plan.cc)。[本次工程验证](checks/README.md)记录了生产与诊断构建、Oxazole 完整能量流程以及 TPE 的输入复现。

| GPU 检查 | 用途 |
|---|---|
| [check.cc](checks/check.cc)、[check_schedule.cc](checks/check_schedule.cc) 和 [check_lease.cu](checks/check_lease.cu) | 小张量算子、缓存复用、RHF 到 CASSCF 的设备缓冲交接 |
| [check_encode.cu](checks/check_encode.cu)、[check_mma.cu](checks/check_mma.cu) 和 [check_streamed.cu](checks/check_streamed.cu) | Ozaki II 编码、矩阵乘法与流式归约 |
| [check_hessian.py](checks/check_hessian.py) | 用相同试探向量逐个对照轨道 Hessian 作用 |
| [capture.py](checks/capture.py)、[replay.py](checks/replay.py) 和 [replay.cc](checks/replay.cc) | 捕获并回放同一批 DF 张量和微迭代向量 |

## 历史实验

[归档](archive/)保留独立实验的原始统计、当时使用的门限和构建信息。短程与完整计算的计时范围不同。

- **TPE** 的[三步短程实验](archive/tpe_short.md)、[轨道迭代](archive/iteration.md)和[回归对照](archive/tpe_regression.md)记录了编码、DF 交接及微迭代的变化。
- **噁唑** 的[梯度与 NAC 研究](archive/oxazole.md)记录了 GPU CASSCF 和 CPU XMS-CASPT2 之间的交接。
- **调度与精度** 的独立实验包括 [CI 调度](archive/ci_schedule.md)、[自适应混合精度](archive/adaptive_precision.md)、[CI 精度检查](archive/adaptive_ci.md)和[分块 Schur 预条件](archive/schur_block.md)。
