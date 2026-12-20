# 单卡 CASSCF 的 CI 自适应调度

2026-12-19，在同一张 RTX 3090 上交替运行原版和新版。TPE 热态单步中位数从 **1.2928 s 降到 1.2738 s**，缩短 1.47%。Oxazole 正式版的完整 CASSCF 中位数从 **1.92 s 增至 1.94 s**。Oxazole 完整计时和 TPE 三步累计均计入首次选择内核的开销，TPE 热态单步只取后两步。两套输入均维持原有的 CI 收敛阈值，未开启 `adaptive_fci_thresh`。

## 调度依据

- [Davidson](../../../../../src/multi/casscf/cuda/ci/davidson.cuh) 用第一组 CI 向量在同一条 CUDA 流上分别比较两种 Gram 乘法、两种旋转。预热后按正反顺序各测一次，分别取较短时间。根据实测 FP64 吞吐率、显存带宽、启动耗时以及 CSF 行数、根数、子空间容量，[调度器](../../../../../src/multi/casscf/cuda/ci/plan.h) 估算增量更新和全量重建投影的代价。它没有试跑两个完整的求解器。小型 Ritz 分解仍受共享内存和内核容量限制，秩不足或残差异常时保留原有回退路径。
- [RDM 和 Schur 的批量 Gram 乘法](../../../../../src/multi/casscf/cuda/ci/gram.cuh) 各自按矩阵形状、批大小、步长和对称性缓存选择。分块数由 CSF 长度、输出块数、内核驻留能力和归约开销估算，并限制临时存储。第一次调用各算一次 cuBLAS 和分块版本，后续复用选择。[Schur](../../../../../src/multi/casscf/cuda/ci/schur.cuh) 还依据实际驻留块数安排投影，按回收子空间的当前秩和设备速率选择逐列或成块正交化。
- 对照结果在 GPU 上计算范数。候选内核需满足 `||A-B|| ≤ 1e-12 max(1, ||A||, ||B||)`，且耗时优势大于一次实测启动时间。Davidson 每轮收敛后仍重新计算 Hamiltonian 作用并独立检查残差。AO、辅助基组和占据轨道数继续参与显存预留以及显式、隐式 Hamiltonian 的选择。调度没有分子或 GPU 型号查找表。

## TPE 短程迭代

沿用[上轮回归测试](tpe_regression.md)的合成单体、初态生成方式和参数，等权 SA2-CAS(8,8)，aug-cc-pVDZ / aug-cc-pVDZ-JKFIT，778 个 AO，2876 个辅助基函数，1764 个 CSF。单进程 12 线程。每个程序独立启动四次，固定三次宏迭代。热态单步先取第 2、3 步的平均，再对四次运行取中位数。以下各列独立取中位数，单位为秒。

| GPU 版 | 第 1 步 | 第 2 步 | 第 3 步 | 热态单步 | 三步累计 | CI/RDM | 28 次微迭代 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原版 | 1.1993 | 1.1840 | 1.4016 | 1.2928 | 3.7863 | 0.1410 | 2.2885 |
| 自适应 | 1.1865 | 1.1670 | 1.3806 | 1.2738 | 3.7341 | 0.0875 | 2.2890 |

三步的 CI 迭代数为 10、8、8，轨道微迭代数为 9、8、11。使用隐式 Hamiltonian，28 次 Hessian 向量乘积和 3 次轨道更新均在 GPU 上完成。每次 RHF 均为 30 步，能量为 −996.30033648851622 Eh，首步两态能量一致。三步使用 `MACRO_WALL` 计时，排除 RHF、DF 初始化、半正则化和末尾 CI。四组热态单步差值（新版减原版）依次为 -14.57、-20.15、-18.85、-13.30 ms。结果只代表这三步。

## Oxazole 完整 CASSCF

使用[项目输入](../../../../../examples/xms_opt/02_large_cas_efn_native_csf.json)的 SA8-CAS(12,10)，aug-cc-pVDZ / aug-cc-pVDZ-JKFIT，142 个 AO，526 个辅助基函数，13860 个 CSF。单进程 8 线程。两版都从同一 RHF 存档启动，采用显式 CSR Hamiltonian，完成 16 次宏迭代、140 次微迭代、214 步 CI Davidson 和 32 次 Schur 响应。计时取正式版 `METHOD: CASSCF`，包含初始化、收敛和半正则化，排除 RHF、XMS-CASPT2、梯度和 NAC。

| GPU 版 | 独立进程 CASSCF 耗时 / s | 中位数 / s | CI/RDM / s | 微迭代 / s | 低于 2 s |
|---|---|---:|---:|---:|---:|
| 原版 | 2.04、1.92、1.91、1.92、1.92 | 1.92 | 0.479 | 0.742 | 4/5 |
| 自适应 | 2.01、1.93、1.93、1.94、1.94 | 1.94 | 0.494 | 0.739 | 4/5 |

另做两组诊断版对照，核对初始轨道与[既有 8 核 CPU 记录](oxazole_energy.md)的字节一致，最终八态能量与各自正式版逐位一致。第 1 步首次测 Davidson 和 RDM，耗时从 89.78 ms 变为 99.91 ms。第 12 步首次测 Schur，从 128.61 ms 变为 133.80 ms。余下 13 次轨道更新平均耗时从 96.10 ms 变为 96.63 ms。诊断样本只有两组，完整计时仍以正式版为准。

## 首次调用的内核计时

下表取各组 CUDA 事件时间中位数，单位为微秒。两套输入都选用增量 Davidson、分块 Gram 和融合旋转。批量乘法的分块数为本次运行时选择。所有对照内核的归一化误差均小于 10⁻¹²，未触发 Davidson 回退。

| 体系 | 运算 | cuBLAS | 选中内核 |
|---|---|---:|---:|
| TPE | Davidson Gram | 558.08 | 8.19 |
| TPE | Davidson 双旋转 | 17.41 | 3.07 |
| TPE | RDM 批量 Gram，10 块 | 602.11 | 88.58 |
| Oxazole | Davidson Gram | 67.58 | 14.34 |
| Oxazole | Davidson 双旋转 | 70.66 | 9.22 |
| Oxazole | RDM 批量 Gram，6 块 | 8610.75 | 2390.02 |
| Oxazole | Schur 批量 Gram，9 块 | 4279.65 | 1324.70 |

本轮还将 `BAGEL_CAS_DAVIDSON`、`BAGEL_CAS_GRAM` 和 `BAGEL_CAS_SCHUR_FAST` 同时置零，在 `ox_v4-legacy` 中核对回退路径。单次诊断版耗时 3.47 s，16 次宏迭代、140 次微迭代，八态总能量通过 CPU 对照。另将 [CI 实现](../../../../../src/multi/casscf/cuda/ci/ci.cu)编译到 `sm_80` 和 `sm_90` 两种目标架构并核对了生成的 CUDA 二进制。实机性能仅测了 `sm_86`。

## 精度和复核

态能量和两两能隙分别应用项目门限。相同程序的各次运行给出相同的能量，表中对每个唯一对象只计一次。对照 CPU 使用先前的同初态数据，本次未重跑 CPU。

| 对照 | 对象 | 最大绝对偏差 / Eh | abs_fallback | failed |
|---|---|---:|---:|---:|
| TPE 新旧 GPU | 6 个态能量 | 6.366×10⁻¹² | 0 | 0 |
| TPE 新旧 GPU | 3 个能隙 | 1.046×10⁻¹¹ | 0 | 2 |
| Oxazole 新旧 GPU | 8 个态能量 | 5.514×10⁻¹² | 0 | 0 |
| Oxazole 新旧 GPU | 28 个能隙 | 1.791×10⁻¹² | 14 | 11 |
| Oxazole 新 GPU 与 CPU | 8 个态能量 | 4.965×10⁻¹¹ | 0 | 0 |
| Oxazole 新 GPU 与 CPU | 28 个能隙 | 4.724×10⁻¹¹ | 1 | 27 |

态能量全部通过，能隙未通过严格门限，按此前要求保留记录。[逐次计时和精度数据](ci_schedule.json)含输入与可执行文件校验值。原始日志位于集群 `/home/cbwang/bagel-opt-gpu/cas-auto-1219`。TPE 的 `tpe_before-b*` 和 `tpe_v4-b*` 对应两版逐步探针。Oxazole 正式版使用 `real_prodold-b*`、`real_officialv4-b*`，诊断版使用 `ox_before-b*`、`ox_v4-b*`。可在该目录复核 TPE 迭代。

```bash
python3 -B ../next/tools/gpu/research/casscf/iteration.py \
    --before tpe_before-b{1..4}/run.log --after tpe_v4-b{1..4}/run.log
```
