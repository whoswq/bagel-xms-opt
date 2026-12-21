# 单卡电子结构计算的精度和收敛研究

两项研究都使用项目生成的 TPE 单体，轨道基组为 aug-cc-pVDZ，辅助基组为 aug-cc-pVDZ-JKFIT。未核实它与早期 README 的几何构型是否相同。两份报告分别讨论数值算法和多态优化，各自列出实验条件、判断依据和未解决的问题。

| 研究 | 关键对照 | 主要结果 | 数据与复核 |
|---|---|---|---|
| [DF-RHF 的相消误差与 Ozaki II](rhf_precision.md) | 固定白化乘积的两个输入，以 binary128 点积核对 CPU、GPU 和整数分解算法 | 18 模 Ozaki II 在 93 个非零样本列上都比两种原生 FP64 更准。独立谱白化使补偿 CPU 与 GPU 收敛能量相差 6.821×10⁻¹² Eh | [逐列误差](precision/columns.csv) · [RHF 对照](precision/rhf_controls.json) · [复核程序](precision/audit_rhf.py) |
| [SA-CASSCF 的分支与活性空间](casscf/research.md) | 分别改变 RHF 初态、白化、平均态数和活性轨道，以多电子重叠配对 | 同一 GPU 上固定积分，两个相近初态的第一激发能差从 SA2 的 0.006142 Eh 降至 SA3 的 2.49×10⁻¹¹ Eh。扩大活性空间后激发态成分发生改变 | [24 次运行](casscf/data/README.md) · [轨迹与重叠](casscf/sa3/overlap.html) · [后续方案](casscf/research.md#下一步怎样检验-tpe-的活性空间和平均态数) |

## 怎样使用这些结果

- 评价数值算法时，先用[高精度点积](precision/README.md)核对算子，再看[第 0 步](rhf_initial.md)、[固定对称逆平方根](rhf_whitening.md)和[独立谱白化](metric_spectral.md)。[原生 FP64](rhf_native_fp64.json)提供性能和复现基线。
- 比较 CASSCF 时，[ABCD 对照](casscf/abcd/README.md)分离起始轨道和白化的影响。[对称性与曲率](casscf/stability/README.md)检验解的等价性和局部稳定性。[活性空间研究](casscf/sa3/README.md)追踪态成分。TPE 适合的活性空间和平均态数仍需研究。
- [XMS-CASPT2](caspt2/README.md)分别记录固定 CASSCF 归档的 PT2 耗时、从 RHF 起算的连续作业和算子检查。[最新对照](caspt2/DF.md)包含主机上传、设备交接和 Ozaki II。
- [单卡性能基准](casscf/stable/README.md)集中维护八个体系的输入、收敛设置、计时和能量验收。构建与运行见 [CUDA 开发说明](../../../docs/gpu/casscf/INTERNALS.md)和[运行指南](../../../docs/gpu/REFERENCE.md)。

下文保留早期 RHF 优化的配置和计时。各组 SCF 阈值、导出内容和度量算法有差别，不能跨表直接计算加速比。

## RHF 优化经验

单张 RTX 3090 上，TPE 单体的 30 轮 RHF 在保留 CPU 度量求逆时从 **9.381 s 降至 7.468 s**。复算用 `tpe1-resident.json`，白化用 18 模，交换收缩用 12 模，保留 `gpu.reference_metric=true` 和默认的 `gpu.metric_inverse=cpu`。

- **按实际矩阵形状优化。** TPE 只有 88 个占据轨道。[半变换](rhf_fusion.md)直接读取筛选后的三角张量，把编码、INT8 乘加、模约简和 CRT 融合，按 Gram 布局写回。配合下三角 Gram 分块，稳态 J/K 从 130.38 降至 83.93 ms/轮。
- **只复用不变的数据。** 白化时跨面板复用度量编码，每轮只编码一次轨道系数，DIIS 只更新最新残差对应的内积。[实测](rhf_fusion.json)中程序跟踪的显存峰值从 18.07 降至 14.27 GiB。
- **分开测首次调用、预热和完整 RHF。** [Ozaki II 重构](metric_inverse.md)预热后很快，首次求逆仍以 FP64 较快。[投影 Cholesky](metric_subspace.md)只求被截断的子空间，另一组交错复测中整次 RHF 从 7.513 降至 6.472 s。

**历史精度边界。** 融合优化与原 GPU 实现的 16 组能量对照均通过，`failed=0`、`abs_fallback=0`。[原 GPU 与 CPU 参考的差异](rhf_ozaki2.md)及当时四种 GPU 度量求解选项相对 CPU 求逆的超限记录均予保留。

[CASSCF 研究目录](casscf/README.md)收录诊断程序和历史测量。[SA2-CASSCF 固定步数诊断](casscf/archive/tpe_short.md)按宏迭代对齐能量、能隙与耗时。[实测数据](casscf/archive/assessment.json)中的 `scheduling_and_encoding` 记录了优化前、仅改编码、同时改编码和主机调度的交叉对照。[构建指南](../../../docs/gpu/REFERENCE.md)说明 DF-RHF 和 DF-CASSCF 的启用方式。请将生成的输入、二进制、日志、轨迹和 SQLite 文件放在源码树外的独立目录。项目内仅保存复算工具、必要的测试和汇总结果。

## RHF 回归检查

本次使用单张 RTX 3090、一个 MPI 进程、12 个 OpenMP 和 MKL 线程。CPU、CUDA 12.0 和 CUDA 12.9 加 GEMMul8 采用独立的增量构建目录。除另行注明外，SCF 阈值、相对容差和绝对容差均为 `1e-12`。每个对象单独判断。下表各组的 `abs_fallback` 均为零。

| 对照 | 结果 |
| --- | --- |
| 适配前 CPU 与当前 CPU、关闭 GPU 的 CUDA 构建 | 水分子 DF、非 DF 和解析梯度计算的能量一致。每个原子的梯度按三维向量核对，最大差为 3.54e−15。12 个对象，`failed=0` |
| 同步和延迟构造的主机 DF | 1、4、12 线程下，度量矩阵的逆平方根和三中心张量均一致。取消任务后未发布数据，重复提交被拒绝 |
| 水分子的 dense、packed、stream、direct、jk | 两种 CUDA 构建各核对 305 个矩阵或张量和 5 个最终能量，`failed=0`。最大能量差为 2.03e−12 Eh |
| 水分子的 Ozaki II 和流水线 | Ozaki II 核对 62 个矩阵或张量和最终能量。流水线只核对最终能量，能量差为 3.34e−12 Eh。两者均为 `failed=0` |

## 单卡常驻 SCF 迭代

用 [inputs.py](../inputs.py) 生成 `tpe1-pipeline.json` 和 `tpe1-resident.json`。前者仍由 CPU 做 DIIS 和轨道更新，后者启用 `gpu.resident_scf=true`。第三组在常驻版本上设置 `gpu.memory_fraction=0.26`。三组都使用 CPU 参考度量矩阵、Ozaki II 18/12/12 和五轮 DIIS 历史。每组独立启动三次，轮换测试顺序。下表列出进程墙钟时间、J/K 调用总时间及整卡显存采样峰值的中位数。整卡显存由 [time_gpu.py](time_gpu.py) 每 100 ms 采样一次。

| TPE 单体路径 | 墙钟时间（s） | J/K 总时间（s） | 整卡峰值（MiB） | GPU 驻留辅助函数 | RHF 总能量（Eh） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原混合流水线 | 9.569 | 4.387 | 18,909 | 2876 | −996.30033648851622 |
| SCF 常驻 GPU | 9.383 | 4.378 | 19,031 | 2876 | −996.30033648851213 |
| SCF 常驻 GPU，部分 DF 存主机 | 10.672 | 5.193 | 6,635 | 2400 | −996.30033648852623 |

常驻版本预留 87.8 MiB 给轨道、密度、DIIS 历史和求解器工作区。低显存组的分配预算为 6.09 GiB，跟踪的分配峰值为 5.98 GiB。预算不包括 CUDA 上下文和库的内部开销。476 个辅助函数对应的白化张量约占 1.05 GB 主机内存，按块预取，30 轮累计上传 31.53 GB。与全部白化张量驻留显存相比，整卡峰值降低约 65%，用时增加约 14%。若把全部白化张量放在主机内存，可设置 `gpu.df_storage=stream`。显存仍需容纳 SCF 状态和最小 DF 工作块。

在默认预算下，用 Nsight Systems 单独跟踪了两条路径。原混合流水线每轮上传密度和占据轨道、下载 Fock 和残差，共 15,074,528 字节。常驻版从第一次占据轨道构造到最后一次收敛判断，30 轮上传 0 字节，下载 1,872 字节，均为小量数据。其中程序显式读取 1,060 字节，其余来自库内部。统计不含初猜和收敛后的最终矩阵下载。该算例端到端用时缩短约 1.9%，目前保留原路径为默认设置。

九次计算都在 30 轮收敛。两个常驻版本与原混合流水线的能量差分别为 4.09e−12 和 1.00e−11 Eh，六次比较均为 `abs_fallback=0`、`failed=0`。对照下文的 CPU 预白化结果，三组仍相差约 2.57e−8 Eh，九次比较合计 `abs_fallback=0`、`failed=9`。流水线仅核对最终能量。

水分子、水二聚体、能级平移 0.3 且 DIIS 历史为 3 的水分子、DIIS 历史为 1 的水分子，均通过常驻和全主机 DF 两种模式的能量核验。关闭 `gpu.profile` 及其额外的流同步后，水分子的两种模式仍在 18 轮收敛，与 CPU 的能量差分别为 3.08e−12 和 3.18e−12 Eh。另一次压力测试刻意将水分子 `thresh_overlap` 提高到 0.05，删除 5 个方向，CPU 与常驻版本均未在 100 轮内收敛，未计入能量对照。

水分子的常驻 SCF 配合全主机 DF 使用 Compute Sanitizer 2022.4.1 做了显存检查。在同一可执行文件上加载系统的 cuBLAS 和 cuBLASLt 12.0，18 轮完整运行报告 `0 errors`。计时使用的 cuBLAS 12.9 在初始化时报告 `cuCtxGetLimit` 参数错误，仅创建和销毁 cuBLAS 句柄的独立程序也能复现。12.9 的显存检查在 120 秒限时内未跑完，不能将 12.0 的结果用于该配置。

## RHF 已知数值差异

**2026-12-19 回归记录。** 当时按原有的 `1e-12` 规则核对水二聚体的 Fock 矩阵和 TPE 单体的总能量，两项对照各为 `abs_fallback=0`、`failed=1`。以下保留原始结果。后续 [RHF 研究](rhf_precision.md)改用独立高精度参照分析白化误差，单独列出当前收敛能量验收结果。

### 水二聚体的 Fock 矩阵

在 dense 模式下使用默认 GPU 度量矩阵，首次用占据轨道构造 Fock 矩阵时，CPU 和 GPU 使用相同的密度矩阵和占据轨道。两者的 **Fock 矩阵差的 Frobenius 范数为 4.41472e−11**，超过该矩阵的容差。同一次构造中，J 和 K 的差值范数分别为 4.59972e−11 和 2.64652e−12，均通过各自的核验。

重构前后均可复现该差异。单独比较默认模式的最终能量时，差为 2.85e−11 Eh，低于能量容差。显式指定 `reference_metric=true` 后，71 个矩阵或张量和最终能量均通过。

水二聚体由两个相同取向的水分子组成，第二个分子平移了 (3.1, 1.6, 1.3) Å。以下第二个核验命令会复现失败，日志及 `results.json` 会保留具体出错对象。

```sh
python3 -B tools/gpu/inputs.py runs
python3 -B tools/gpu/benchmark.py install-gpu/bin/BAGEL runs/water-dimer-reference.json dimer-ref \
  --cpu-binary install-cpu/bin/BAGEL --modes dense --repeat 1 --verify
python3 -B tools/gpu/benchmark.py install-gpu/bin/BAGEL runs/water-dimer.json dimer \
  --cpu-binary install-cpu/bin/BAGEL --modes dense --repeat 1 --verify
```

### TPE 单体的 RHF 总能量

同一套 778 个 AO、2876 个辅助函数的输入，原版常规 CPU DF 在 100 轮内未收敛，因此采用原有的单进程 CPU 预白化驱动作参照。两条路径独立完成 SCF 后，**GPU 总能量比 CPU 参照低 2.56850e−8 Eh**，差值约为能量容差 9.96e−10 Eh 的 25.8 倍。

| 计算路径 | SCF 迭代次数 | 最终残差 | RHF 总能量（Eh） |
| --- | ---: | ---: | ---: |
| CPU 预白化 DF | 30 | 7.19516e−13 | −996.30033646283118 |
| GPU 流水线 | 30 | 7.14695e−13 | −996.30033648851622 |

GPU 三中心积分筛选现使用 [CPU 实现](../../../src/integral/rys/eribatch_base.cc)中的中心连线距离和原函数筛选阈值。用 direct 模式、CPU 度量矩阵和 `verify=true` 核对初猜时，原始三中心张量误差由 8.60658e−10 降至 2.67849e−12。初猜 J 的误差仍为 2.35357e−8，核验在此停止。另用 CPU 积分和 GPU FP64 J/K，最终能量为 −996.30033648184008 Eh，与 CPU 预白化结果也不符。尚不能把能量差归因于积分筛选或 Ozaki II。

单卡流水线按旧、新、新、旧、旧、新的次序交替运行，两个版本各三次。旧版、新版墙钟时间中位数分别为 9.324 s、9.303 s，J/K 总时间中位数分别为 4.388 s、4.383 s。两版 GPU 能量相差 1.23e−11 Eh。这个对照用于检查重构前后的性能和数值变化，跨后端验收仍以上述 CPU 参照为准。

- [build.sh](build.sh) 默认从已完成的 CUDA 构建生成 [CPU 预白化驱动](packed_cpu.cc)。[analyze.py](analyze.py) 核查 RHF 日志和内存预算。[time_gpu.py](time_gpu.py) 采样进程墙钟时间和整卡显存。
- 本次测试使用 GEMMul8 3.5.7 的独立副本。先执行 `python3 tools/gpu/research/compact_gemmul8.py "$GEMMUL8_ROOT" "$PWD/gram512" --gram-block 512`，再按构建指南用新目录编译库和 BAGEL。该脚本核验版本，只适用于已测试的 double、INT8、fast 组合。标准 GEMMul8 仍可使用，性能可能不同。
- [GPU4PySCF 对照](gpu4pyscf/README.md)采用独立程序及相同几何。[frozen_energy.py](frozen_energy.py) 可用 PySCF 顺序的固定轨道核查度量投影。该对照仅覆盖 RHF。
- [trace_pipeline.py](trace_pipeline.py) 默认读取 RHF 流水线的 Nsight Systems SQLite 数据。传入 `--casscf` 可解析带 NVTX 标记的轨道求解器。
