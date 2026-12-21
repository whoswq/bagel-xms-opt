# Coulomb 度量矩阵的 GPU 逆平方根

本页记录同步求解的基线。后续的[并行启动与投影 Cholesky 测试](metric_subspace.md)包含同一可执行文件下的五组复测。

2026-12-19，单张 RTX 3090。**首次求逆时 FP64 最快，预热后重复求逆时 Ozaki II SYRK 最快。** 完整 RHF 的墙钟中位数以 Ozaki II GEMM 最低，和 FP64 相差约 80 ms。三条 GPU 逆平方根路径都未通过 TPE 能量对照，默认继续用 CPU 求解。[逐次结果](metric_inverse.json)包含全部 20 次主测试和单独的预热测量。

## 固定输入和计时范围

采用 [TPE 单体常驻 SCF](rhf_fusion.md) 输入，778 个 AO、2876 个辅助函数、88 个占据轨道，单 MPI 进程，OpenMP 和 MKL 各 12 线程。使用 CUDA 12.9、cuSOLVER 和 GEMMul8 3.5.7 compact 版，Gram 分块 512。增量编译的四种模式共用同一个可执行文件。每种模式交错运行 5 次，每次从新进程启动，各列独立取中位数。

保留 `gpu.reference_metric=true`，原始二中心积分都由 CPU 生成。只改变 `gpu.metric_inverse`。四组都在 GPU 上执行 18 模白化、12 模交换收缩和常驻 SCF，均在 30 轮收敛。这里只比较度量求逆对各阶段的影响。

| 求逆选项 | 首次求逆 | 后续三中心积分与准备 | 进程墙钟 | 墙钟范围 |
| --- | ---: | ---: | ---: | ---: |
| `cpu` | 1.540 s | 0.73 s | 7.535 s | 7.460–7.592 s |
| `fp64` | 0.391 s | 1.09 s | 6.744 s | 6.649–6.753 s |
| `ozaki2` | 0.484 s | 1.08 s | 6.771 s | 6.758–6.811 s |
| `ozaki2_gemm` | 0.426 s | 1.03 s | 6.664 s | 6.635–6.693 s |

CPU 求逆取日志中的 `computing inverse`，含求解、重构与本地化。GPU 求逆取 `CUDA_METRIC total_s`，从分配工作区和上传原始矩阵到完成对称重构，含初始化、求解器状态和本征值读回。没有下载重构矩阵。CPU 路径求逆期间 GPU 已计算三中心积分。GPU 求逆路径先释放求解工作区再预取三中心积分，因此后续准备阶段变长。整次 RHF 的最佳中位数缩短 11.6%，各 GPU 方案的排名仍受运行波动影响。

## 哪一步受益于 Ozaki II

[实现](../../../src/df/cuda/metric.cuh)按原有规则分解 $J=U\Lambda U^T$，只保留 $\lambda_i>10^{-8}$ 的方向，把本征向量列乘以 $\lambda_i^{-1/4}$ 得到 $X$。重构 $J^{-1/2}=XX^T$ 后补齐上三角。三种 GPU 模式都用 FP64 的 cuSOLVER Dsyevd。Ozaki II 只加速重构，使用 18 个模数。

| GPU 重构 | 首次本征分解 | 首次缩放和重构 | 预热后仅重构 | 预热后完整求逆 |
| --- | ---: | ---: | ---: | ---: |
| cuBLAS FP64 SYRK | 323.9 ms | 59.1 ms | 57.12 ms | 364.12 ms |
| Ozaki II SYRK | 323.2 ms | 155.3 ms | 4.52 ms | 311.58 ms |
| Ozaki II GEMM | 325.6 ms | 91.8 ms | 7.34 ms | 314.15 ms |

独立测试预分配工作区，每项预热 2 次，再测 7 次取中位数。仅重构时输入为同一份已缩放的 GPU 本征向量。完整求逆时每次重新上传原始矩阵并求解。在此条件下，Ozaki II SYRK 的重构加速 12.6 倍，完整求逆耗时下降 14.4%。

单独采集的 Nsight Systems 轨迹中，首次 18 模下三角逆缩放内核对应的主机 `cudaLaunchKernel` 调用耗时 142.93 ms，同一段 GPU 内核之间有约 140.6 ms 的空隙。首次调用的额外开销抵消了 SYRK 的算术收益。完整 GEMM 计算了更多输出，但与后续白化使用相同类型的全矩阵重构内核，实测后续准备时间也有所缩短。

## 数值限制

CPU 和 GPU 的截断都删除 2 个方向。GPU 最大被删本征值约为 7.59e−9，最小保留本征值约为 1.84e−8。相同的截断数不能保证两个投影相同。对同一组 GPU 本征向量，两个 Ozaki II 重构相对 FP64 的 Frobenius 范数误差均约 2.33e−15。三种 GPU 结果相对 CPU 逆平方根的误差均约 4.74e−6。未单独确定最终能量对这些误差敏感的全部原因。

| 求逆选项 | TPE 能量（Eh） | 相对原 CPU 求逆路径的绝对差（Eh） |
| --- | ---: | ---: |
| `cpu` | −996.30033648851349 | 0 |
| `fp64` | −996.30033592510381 | 5.63e−7 |
| `ozaki2` | −996.30033638289751 | 1.06e−7 |
| `ozaki2_gemm` | −996.30033638289751 | 1.06e−7 |

参考值来自 CPU 求逆加 GPU SCF。TPE 能量容差约为 9.96e−10 Eh。三种实验路径各 5 次共 `failed=15`、`abs_fallback=0`。另测单个水分子，三种 GPU 路径均在 18 轮收敛且通过能量对照，`failed=0`、`abs_fallback=0`。含负本征值、零本征值、等于阈值和奇数维尾块的解析对角矩阵测试通过。

## 复算

按[构建说明](../../../docs/gpu/REFERENCE.md)配置 cuSOLVER 和 GEMMul8。由 `python3 -B tools/gpu/inputs.py "$out"` 生成输入，在 `tpe1-resident.json` 的 `molecule.gpu` 中轮换表中四种 `metric_inverse`，打开 `profile`。用 [analyze.py](analyze.py) 解析计时。实验模式会直接使用 GPU 投影，包括秩亏情形。删除该选项即可恢复原路径。

在项目根目录执行以下命令可单独对比矩阵。令 `CUDA_BUILD` 指向完成编译的目录，`GEMMUL8_ROOT` 指向所用的库。导出程序只生成二中心矩阵及 CPU 逆平方根，不构造三中心积分。

```sh
bash tools/gpu/research/build.sh "$CUDA_BUILD" "$out/metric" packed_cpu
"$out/metric/packed_cpu" "$out/tpe1-cpu.json" "$out/raw.bin" "$out/cpu.bin"
nvcc -std=c++20 -O3 -arch=sm_86 -DBAGEL_CUSOLVER -DBAGEL_GEMMUL8 -I. \
  -I"$GEMMUL8_ROOT/include" tools/gpu/research/check_metric.cu \
  "$GEMMUL8_ROOT/lib/libgemmul8.a" -lcusolver -lcublasLt -lcublas -o "$out/check_metric"
"$out/check_metric"
"$out/check_metric" 2876 1e-8 "$out/raw.bin" "$out/cpu.bin"
```

最后一个命令在本次 TPE 样本上报告 `cpu_failed=3 gpu_failed=0`，按矩阵精度验收结果返回状态码 1。
