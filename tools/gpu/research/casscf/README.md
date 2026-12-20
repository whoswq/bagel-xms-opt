# CASSCF 研究、数据与程序

**[TPE 的态平均 CASSCF 为什么会收敛到不同的解](research.md)** 是本项研究的主报告。它用 [DF-RHF 精度实验](../rhf_precision.md)导出的轨道构造初态，分别检查积分精度、优化分支和态平均模型。对目前测试的合成构型，SA3 减弱了两份相近 RHF 初态带来的分歧。换用较远初态仍有多解，增加两条活性轨道也改变了参与平均的态。TPE 的活性空间大小、轨道组成和平均态数仍需[交叉检验](research.md#下一步怎样检验-tpe-的活性空间和平均态数)。

| 要查的内容 | 入口 |
|---|---|
| 能量、收敛、耗时与逐项验收 | [数据说明及复核](data/README.md) · [24 次运行](data/runs.csv) · [23 组对照](data/comparisons.csv) · [9 组曲率](data/curvature.csv) |
| 初态、白化和波函数 | [ABCD 设计](abcd/README.md) · [态重叠](abcd/overlap.md) · [分子对称性和局部曲率](stability/README.md) |
| 优化前后和独立流程 | [固定轨道起点与步数](fast/README.md) · [独立 RHF 与积分交接](spectral/README.md) |
| 态平均与轨道选择 | [SA2、SA3 与两套活性空间](sa3/README.md) · [交互图](sa3/overlap.html) · [快照复算](sa3/reproduce.md) |
| 工程实现 | [CUDA 模块](../../../../src/multi/casscf/cuda/README.md) · [运行指南](../../README.md#pipelined-rhf-followed-by-casscf) · [诊断程序构建](../build.sh) |

## 历史基准和工具

[五套体系的能量基准](energy_suite.md)覆盖从分子输入、独立 RHF 到态平均 CASSCF 收敛的整段计算。可在[交互报告](energy_suite.html)中按体系筛选，也可下载[正式测量](energy_suite.csv)、[逐态能量与能隙差](energy_differences.csv)和[含诊断实验的完整数据](energy_suite.json)。这些时间与精度对应当时的程序，不能直接归给当前版本。历史 CI 内核选择开关只在 `probe` 和 `efn` 诊断程序中生效。

## 选择对照

| 问题 | 工具 | 比较范围 |
|---|---|---|
| 独立运行能否达到相同能量，时间花在哪里 | [energy_suite.py](energy_suite.py) 和 [energy_stages.py](energy_stages.py) | 正式计时与同步分段、固定轨道、切换 DF 度量的诊断分开统计 |
| 从同一份 RHF 存档出发，CASSCF 如何表现 | [full_inputs.py](full_inputs.py)、[full_run.sh](full_run.sh) 和 [full_summary.py](full_summary.py) | 先生成 CPU 轨道，再比较两个后端的初始系数、各态及两两能隙 |
| 只改一个算子后，迭代耗时和轨迹是否变化 | [short_probe.py](short_probe.py)、[iteration.py](iteration.py) 和 [summary.py](summary.py) | 固定宏步数，核对微步、CI 步数、残差和能量 |
| 如何复查 Oxazole 原有单体系测量 | [oxazole.sh](oxazole.sh)、[oxazole_energy.py](oxazole_energy.py) 和 [oxazole.py](oxazole.py) | 使用 `--energy` 只跑 CASSCF 能量，默认流程还测量 XMS-CASPT2 梯度和 NAC |

收敛后的 RHF 总能量、各态能量和每对能隙分别按 [项目精度规则](../../README.md#accuracy-criteria)验收。中间步偏差只用于诊断。若轨道优化到达不同的解，应同时报告能量差、迭代数和初态，避免把两条轨迹的用时比解释为相同工作的加速比。

## 复核记录

在仓库根目录运行以下命令，可从已有日志导出独立的一份 CSV 和 JSON。示例使用集群上原测量目录，输出写到临时目录，保留已发布的数据。

```bash
study=tools/gpu/research/casscf
raw=/home/cbwang/bagel-opt-gpu/energy-suite-1220
out=$(mktemp -d)
python3 -B "$study/energy_suite.py" "$raw" --output "$out"
for file in energy_suite.json energy_suite.csv energy_differences.csv; do
    cmp "$study/$file" "$out/$file"
done
```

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

[归档](archive/)保留各版本的原始统计、当时使用的门限和构建信息。短程与完整计算的计时范围不同。

- **TPE** 的[三步短程实验](archive/tpe_short.md)、[轨道迭代](archive/iteration.md)和[回归对照](archive/tpe_regression.md)记录了编码、DF 交接及微迭代的变化。
- **Oxazole** 的[同轨道能量](archive/oxazole_energy.md)和[含梯度与 NAC 的流程](archive/oxazole.md)分别记录两类计算。
- **trans-Stilbene** 的[双 ζ 基组](archive/stilbene_energy.md)、[三 ζ 基组](archive/stilbene_tz_energy.md)与[三 ζ 驻留计算](archive/stilbene_tz_resident.md)记录了不同空间、基组及显存条件。
- **调度与精度** 的独立实验包括 [CI 调度](archive/ci_schedule.md)、[自适应混合精度](archive/adaptive_precision.md)、[CI 精度检查](archive/adaptive_ci.md)和[分块 Schur 预条件](archive/schur_block.md)。
