# XMS-CASPT2 的设备积分与跨态源项

2026-12-21，单张 24 GiB RTX 3090、单进程、4 个物理核、OpenMP 和 MKL 各 4 线程。GCC 12、Intel MPI、MKL、CUDA 12.9、cuSOLVER 和 GEMMul8。上一版为[分母和 Schur 已上卡的版本](STAGES.md)。本次新增的 [DF 交接、Fock、源项和 Ozaki II](../../../../docs/gpu/caspt2/README.md)只用于能量。单独列出固定参考态和从 RHF 起算的结果。

全部计时以独立进程轮换三次，表中使用各列的中位数，单位为秒。设备锁等待时间和额外算子对照均不计入。未挂外部分析器。主机上还有其他任务。PT2 取 `METHOD: SMITH`，含 MO 积分、RDM、分母、迭代和有效哈密顿量，排除归档读取、RHF 与 CASSCF。进程墙钟含启动，整程探针还记录每个宏步。不同列的中位数不一定来自同一次运行。

## 复用同一 CPU SA-CASSCF 归档

[逐次结果](results/df-perf/results.json)使用 singlet CSF、SS-SR XMS、冻结核、虚位移 0.2、`auto_codegen=2`、`maxtile=24`、`thresh=1e-10`。两版均开启 `gpu_rdm`、`gpu_subspace`、`gpu_residual`。新版再开启 `gpu_df` 和 `reuse_df`。归档没有可继承的设备存储，执行主机三角区上传和 GPU 白化。两版 PT2 的 Ozaki II 均关闭。

| 体系 | 上版 PT2 | 本版 PT2 | 时间缩短 | MO 积分 | RDM 与分母 | 能量求解 | 进程墙钟 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 富烯 SA3-CAS(6,6) | 0.72 | 0.53 | 26.4% | 0.36 → 0.19 | 0.07 → 0.07 | 0.24 → 0.22 | 1.53 → 1.27 |
| 环氧乙烷 SA3-CAS(6,7) | 1.70 | 1.42 | 16.5% | 0.54 → 0.30 | 0.16 → 0.16 | 0.88 → 0.86 | 2.66 → 2.33 |
| 噁唑 SA8-CAS(12,10) | 4.95 | 4.76 | 3.8% | 0.31 → 0.16 | 2.79 → 2.77 | 1.54 → 1.58 | 5.73 → 5.52 |
| 反式二苯乙烯 SA5-CAS(10,10) | 10.47 | 8.34 | 20.3% | 2.03 → 0.71 | 1.80 → 1.80 | 5.80 → 5.09 | 12.22 → 10.05 |

上传路径的 Fock 时间包含 CUDA 初始化与白化，前三例分别由 0.135、0.254、0.126 增至 0.175、0.266、0.144。第二次变换和 Gram 已有设备半变换可用，K2ext 时间分别由 0.222、0.289、0.183 降至 0.019、0.035、0.020。反式二苯乙烯的 Fock 从 1.025 降至 0.441，K2ext 从 1.009 降至 0.271。源项和基底变换在主机合并，34,656,769 个 aibj 元素只生成一次，中位 0.052 秒。进程峰值 RSS 中位数由 11,049 降至 8,795 MiB。七个其余扇区仍逐态处理。噁唑中 RDM 与分母占本版 PT2 的 58%，其中大分母对角化约 1.48 秒。

以各例上版第一个进程为基准，另五个进程共核对 95 个态和 220 个两两能隙，最大偏差分别为 1.12×10⁻¹¹ 和 2.15×10⁻¹¹ Eh，终值 `failed=0`、`abs_fallback=0`。四例各根迭代总数为 25、45、80、48，两版各次一致。最大最终残差 8.08×10⁻¹¹。895 个共同未收敛步骤的打印残差一致。当前求解模式只给最终全精度态能量，不能据此核验中间 PT2 能隙。

## 从 RHF 到 XMS 连续运行

[富烯、噁唑](results/df-times/results.json)轮换上版、主机上传和设备交接。[反式二苯乙烯](results/df-times-dz/results.json)轮换上版、设备交接和交接后再开启 Ozaki II。GPU CASSCF 的选项和初猜固定。每次交接都核对 `source=casscf host_ao=0` 和 `device_factors=1`，原始主机 AO DF 张量没有保留。下表给出 PT2 直接使用 FP64 时的变化。

| 体系 | 上版 PT2 | 本版上传 PT2 | 本版交接 PT2 | Fock 上版 → 交接 | K2ext 上版 → 交接 | CASSCF 上版 → 交接 | 整程上版 → 交接 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 富烯 | 0.46 | 0.34 | 0.34 | 0.101 → 0.011 | 0.064 → 0.026 | 0.26 → 0.22 | 1.77 → 1.61 |
| 噁唑 | 4.82 | 4.66 | 4.67 | 0.136 → 0.019 | 0.083 → 0.032 | 1.53 → 1.48 | 7.69 → 7.41 |
| 反式二苯乙烯 | 10.23 | 未测 | 7.92 | 1.064 → 0.084 | 0.899 → 0.300 | 9.20 → 8.59 | 21.56 → 18.52 |

富烯和噁唑中，继承设备积分使 Fock 进一步缩短，但 PT2 时间与本版上传相近。对反式二苯乙烯，交接版相对上版的 PT2 和整程分别缩短 22.6% 与 14.1%。这包含源项及两次变换的变化。未独立拆出交接一项对该例的贡献。CASSCF 复用了 RHF 的设备数据，优化器和收敛阈值保持原样。

三例各 9 次，与各自上版首个进程相比，另外 24 次共检查 128 个 XMS 态和 328 个两两能隙。最大绝对差分别为 1.25×10⁻¹¹ 和 2.03×10⁻¹¹ Eh，全部通过。各例 CASSCF 宏步与微步依次为 5/34、11/83、61/529，没有拒绝步，同一例的共同宏步没有诊断超限。各根 PT2 步数与归档表一致。旧版及上传版富烯未触发原始 DF 路径的活性积分核验。

### Ozaki II

反式二苯乙烯有 8,307 个轨道对和 1,256 个辅助函数。三次自动选择都接受 2,048 阶非对角块，首块原生 DGEMM 和 Ozaki II 的中位时间为 19.81 与 1.90 毫秒，完整块的最大相对偏差 1.19×10⁻¹⁵。每次完成六块并复用三次左输入，保留对角和尾部的 FP64。K2ext 中位数 0.300 → 0.218 秒，整个 PT2 却为 7.92 → 8.04 秒，整程 18.52 → 18.67 秒。能量求解阶段中位数从 5.01 变为 5.16 秒。三个样本没有显示整段加速。保留 `ozaki="off"` 为默认值。

[独立 Gram 测试](results/df-ozaki.txt)覆盖主机和设备输入、非整块尾部、预算和指数范围拒绝，共 10 项，`failed=0`、`abs_fallback=0`，相对误差最大 6.16×10⁻¹⁶。独立进程第一项仅 91 阶，强制调用约 154 毫秒，自动模式跳过该尺寸。[独立 Fock 测试](results/df-fock.txt)用标量循环检查三个矩阵及完整因子，覆盖冻结核、旋转、不等长占据块，16 项全部通过，最大相对偏差 7.06×10⁻¹⁶，4 次低预算申请均拒绝。

## 精度诊断

首版从原始 DF 先投影再白化。固定归档的噁唑 K2ext 相对差 3.10×10⁻¹¹，反式二苯乙烯三个 Fock 最大相对差 2.15×10⁻¹²，严格核验分别失败 1 项、3 项。上传两个 AO 方向的重试仍失败。另将富烯的设备白化输入和重新投影原始 AO 的结果直接相比，K2ext 相对差 4.87×10⁻¹²。以上失败保留在实验目录的 `verify0`、`tryraw` 和 `hotpilot`，不混入新版通过数。

最终版让归档与直接交接使用相同的先白化后投影顺序。对归档输入，先独立构造 CPU 白化三角区并核验整块，再在同一份白化数据上独立计算 CPU Fock 和用旋转后系数重新变换的完整 K2ext。交接输入仅在核验或必要回退时回传白化三角区。固定算子的门限按[验收规范](../../../../docs/gpu/VALIDATION.md)执行，原始 CPU 路径仍独立计算物理终值。

[独立 CPU 与 GPU 整程](results/df-flow/results.json)包括富烯和噁唑，分别从 RHF 起算，GPU 打开全量核验。RHF、CASSCF 态和 CASSCF 能隙的最大偏差分别为 1.88×10⁻¹²、8.76×10⁻¹¹ 和 1.13×10⁻¹⁰ Eh，XMS 的 11 个态和 31 个能隙最大偏差为 7.37×10⁻¹¹ 和 9.60×10⁻¹¹ Eh。两例全部终值通过，活性积分全张量通过。共同未收敛 CASSCF 宏步各 4、10 个，态能量均未超限。噁唑第 1–9 个宏步的能隙超出诊断门限，最大偏差 1.18×10⁻¹⁰ Eh，与[上一轮](STAGES.md)同样有 9 步超限。两端宏步、微步数和最终解一致。

[四例归档全量对照](results/df-check/results.json)各跑一次纯 CPU 和开启 `gpu_verify`、`ozaki="check"` 的 GPU。共 19 个态、44 个能隙，最大偏差分别为 1.12×10⁻¹¹ 和 2.09×10⁻¹¹ Eh，全部通过，逐根迭代步数相同。算子共 6,872 项，`failed=0`、`abs_fallback=11`，11 项均来自子空间。全量核验在完整源项路径上另外构造第一根共享扇区进行对照，实际共享路径由上文的非核验运行覆盖。

| 算子 | 完整对照项数 | 最大相对偏差或说明 |
|---|---:|---|
| 三角区白化 | 4 | 6.87×10⁻¹³ |
| 三个 AO Fock | 12 | 1.29×10⁻¹⁴ |
| K2ext 含转置 | 4 | 2.07×10⁻¹⁴ |
| Ozaki II 与 FP64 完整 Gram | 4 | 逐例见 `CASPT2_GPU_OZAKI` |
| aibj 源项与逆度量变换 | 4 | 四例差范数均为 0 |
| RDM 面板、分母和 Schur | 82、76、152 | 均未使用绝对门限 |
| A1 残差和子空间 | 1,386、5,148 | 子空间 11 项使用绝对门限 |

[1 MiB 富烯](results/df-budget/results.json)的 Fock 和 K2ext 回退 CPU，仍有 9 次 GPU RDM 面板对照。[80 MiB 噁唑](results/df-partial/results.json)在 GPU 完成 Fock 和因子后，Gram 超出余下预算，切回主机重建并计算，最大能隙偏差 1.61×10⁻¹¹ Eh。[隐藏设备](results/df-nocard/results.json)与[纯 CPU 构建](results/df-no_cuda/results.json)的富烯均与 CPU 相同。未注入设备执行中断，未测多进程、梯度和非绝热耦合。

最后收紧了 CPU 参考计算的异常处理，只有三个矩阵齐备才发布结果。性能与独立两例整程采用该改动前的二进制。重链后运行四例全量核验、上述回退、[富烯整程复测](results/df-last/results.json)和 CPU 测试。三项 Boost 用例、七项 XMS 脚本测试及 25 项 CASSCF 脚本测试均通过。

## 复现

使用[上一轮](STAGES.md)相同的四份 CPU 归档和表。常规 CUDA 与 CPU 构建均需启用 SMITH。全量试点需要 CUDA 构建链接 GEMMul8。分别用各自构建执行 `bash tools/gpu/research/build.sh "$build" "$out" probe` 生成上一版和本版探针。设置 `old`、`cuda`、`cpu` 指向可执行程序，`oldprobe`、`probe` 指向探针，`archives`、`tables` 指向归档和 CSF 表目录。按[开发流程](../../../../docs/gpu/DEVELOPMENT.md)锁定单卡和四个物理核，以下命令在锁内执行，输出目录均须为新目录。

```bash
bench=tools/gpu/research/caspt2
oldopt='previous={"gpu_rdm":true,"gpu_subspace":true,"gpu_residual":true}'
opt='resident={"gpu_rdm":true,"gpu_subspace":true,"gpu_residual":true,"gpu_df":true,"reuse_df":true}'
audit='resident={"gpu_rdm":true,"gpu_subspace":true,"gpu_residual":true,"gpu_df":true,"reuse_df":true,"gpu_verify":true,"ozaki":"check"}'
python3 -B "$bench/bench.py" "$archives" df-perf --csf --cases fulvene:3 oxirane:3 ox:8 dz:5 \
  --variant previous="$old" --variant resident="$cuda" --options "$oldopt" --options "$opt" --repeat 3
python3 -B "$bench/check_results.py" df-perf/results.json --variant resident --gram ox dz
python3 -B "$bench/bench.py" "$archives" df-check --csf --cases fulvene:3 oxirane:3 ox:8 dz:5 \
  --variant cpu="$cpu" --variant resident="$cuda" --options "$audit"
python3 -B "$bench/check_results.py" df-check/results.json --variant resident --gram fulvene oxirane ox dz --extended
python3 -B "$bench/pipeline.py" "$tables" df-flow "$probe" --cases fulvene ox \
  --gpu-residual --gpu-df reuse --ozaki check --verify
python3 -B "$bench/fusion.py" "$tables" df-times "$oldprobe" "$probe" --cases fulvene ox --repeat 3 --upload
python3 -B "$bench/fusion.py" "$tables" df-times-dz "$oldprobe" "$probe" --cases dz --repeat 3 --ozaki
```

将 `--audit` 附加到各运行命令，仅重读已有作业。报告和复核文件已经逐字节比较。预算和不可用设备对照的具体选项保存在各报告的 `options` 字段。1 MiB 的核验加 `--fallback budget --gram fulvene`，另两种设备回退分别加 `--fallback nocard`、`--fallback no_cuda`。80 MiB 结果须同时查看 `CASPT2_GPU_FOCK backend=cuda` 和 `CASPT2_GPU_K2EXT backend=cpu`、`reason=budget device_factors=1`。

[独立 Fock](check_fock.cc)链接 CUDA 构建的 `src/cuda_caspt2_fock.o`、cuBLAS 和 cudart。[独立 Gram](check_ozaki.cc)链接 `src/cuda_caspt2_k2ext.o`、GEMMul8、cuBLASLt、cuBLAS 和 cudart，运行加 `--require-ozaki`。脚本测试使用 `python3 -B -m unittest test_bench` 和 `python3 -B -m unittest test_stable`，分别从本目录和 `../casscf/stable` 运行。CPU 构建的 `src/TestSuite` 使用 `--run_test=TEST_SMITH/CASPT2_Opt:TEST_FCI/RDM34_CONTRACTIONS,RDM34F_BRA_BATCH`。
