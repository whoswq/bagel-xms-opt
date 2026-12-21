# 实现清单与清理记录

首轮范围为 GPU 实现、CPU 交接、实验及论文复现工具。下表按实际入口分类。缺少调用证据时先保留，写清下次需要验证什么。

## 已移除和修正

- 去掉 GPU 实验与论文复现的文件摘要生成、重复的校验函数、清单生成命令和 ABCD 探针的 OpenSSL 链接。新记录使用运行条件、输入结构、日志长度、维度及数值检查。需要判断两个现有文件是否相同时，分块比较内容。旧记录仅作历史输入。
- [基准审计](../../tools/gpu/research/casscf/stable/audit.py)区分旧样本与新样本，校验运行状态、收敛、线程、选轨、CSF 表和逐项结果。[单元测试](../../tools/gpu/research/casscf/stable/test_stable.py)覆盖等长不同内容、表被改动、日志截断与门限边界。
- [预条件器](../../src/multi/casscf/cuda/ci/precondition.h)是编译依赖。补齐 [Makefile.in](../../src/Makefile.in) 与 [Makefile.am](../../src/Makefile.am) 的对应项，避免增量构建沿用旧对象。

## 保留的实现和待核问题

| 实现 | 仍有用途的证据 | 接手时如何验证 |
|---|---|---|
| [Rys 插值](../../src/integral/cuda/rys.cuh) | [生成器](../../src/integral/cuda/tables.py)写出调用。只搜已有源码会漏掉 | 清空独立构建目录后重新生成并编译 |
| [主机延迟 DF](../../src/df/deferred_df.h)及 [RHF 后端](../../src/scf/hf/rhf_backend.h) | 验证、CPU 梯度、设备缓冲不满足交接条件时仍需要主机数据 | 运行 [check_deferred](../../tools/gpu/research/check_deferred.cc) 与 [交接检查](../../tools/gpu/research/casscf/checks/check_lease.cu) |
| [CI 调度](../../src/multi/casscf/cuda/ci/plan.h)与多个矩阵表示 | 规模、内存和数值保护触发不同路径。单个小体系不足以覆盖 | 查看 `CUDA_CI_PLAN`、重启和回退，覆盖不同预算下的[计划测试](../../tools/gpu/research/casscf/checks/check_plan.cc) |
| [精度选项](../../src/multi/casscf/cuda/options.h) | 自适应精度和试探向量的低精度路径有独立开关和[历史实验](../../tools/gpu/research/casscf/archive/adaptive_precision.md) | 在相同输入上分别强制 FP64 和候选路径，检查实际使用次数和终值 |
| [CI 调参开关](../../src/multi/casscf/cuda/ci/tuning.h) | [噁唑脚本](../../tools/gpu/research/casscf/oxazole.sh)、[选项测试](../../tools/gpu/research/casscf/checks/check_options.cc)及诊断构建仍使用 | 待查能否把剩余诊断代码移出生产构建。须先对照普通和诊断构建的输入及输出 |
| [PT2 双激发内核](../../src/pt2/cuda/csf_pairs.cuh) | [CASPT2](../../src/smith/caspt2/cuda/rdm.cu)按较大轨道对索引分组，[NEVPT2](../../src/pt2/nevpt2/cuda/gram.cu)按较小索引分组。两种三角存储顺序分别与对应主机程序匹配 | 运行[独立内核检查](../../tools/gpu/research/caspt2/check_cuda.sh)和[固定归档全量对照](../../tools/gpu/research/caspt2/DF.md#复现)，核对 RDM 面板计数和两个方向的投影 |
| [XMS-CASPT2 常驻求解](../../src/smith/caspt2/resident_solver.h) | 主机保存原始右端，设备预算不足或重启失败时可恢复。直接交接的白化三角区保留到 [MO 变换](../../src/smith/moint.cc)结束 | 检查[设备选择与回退日志](caspt2/README.md)，分别复测低显存、隐藏设备和无 CUDA 构建 |
| [历史探针](../../tools/gpu/research/build.sh) | 部分由脚本生成或仅在重放历史实验时链接 | 逐个检查生成入口、归档引用和可替代的复现命令 |

首轮移除了曲率位移计算中从未读取的两个局部切片。ABCD 的分派生成器仍有 SA3 和稳定性研究调用，已修复它对旧 DF 检查语句的依赖，加入生成回归。CPU、CUDA、基准探针和独立 ABCD 程序均已重建。

本轮未找到可以安全删除的生产 CUDA 内核。对下一批候选，先列符号、构建条件、调用方及最后一份实验，检查字符串选项、生成代码、模板和失败回退。确认不再使用后删除实现及专用开关，重建 CPU 与 CUDA，复测相关算例并在此记录结果。

## 集群磁盘

使用 `du -sh` 和 `find` 查明空间归属。先核对运行进程、锁、软链接、报告、脚本和数据清单。只清理已结束任务的临时文件及经 `cmp` 确认相同、无引用的多余副本。凡被引用过的中间文件，包括积分张量、轨道、CSF 表和快照，即使内容相同也保留。记录清理范围、释放空间和保留理由。
