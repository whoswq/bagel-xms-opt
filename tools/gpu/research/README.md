# 单卡基准与精度核查

[构建指南](../README.md)说明单卡 DF-RHF 的启用方式。请将生成的输入、二进制、日志、轨迹和 SQLite 文件放在源码树外的独立目录。项目内仅保存复算工具、必要的测试和汇总结果。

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

**2026-12-19 阶段结论**　水二聚体的 Fock 矩阵差异和 TPE 单体的总能量差异暂不影响本轮 RHF 重构收尾，现阶段不再追查。保留原有 `1e-12` 验收标准和实测结果，两项对照各为 `abs_fallback=0`、`failed=1`。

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
- [trace_pipeline.py](trace_pipeline.py) 读取 RHF 流水线的 Nsight Systems SQLite 数据。
