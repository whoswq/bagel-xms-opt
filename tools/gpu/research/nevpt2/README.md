# SC-NEVPT2 与多参考微扰生成器验证

研究多个态的混合、锥形交叉或非绝热耦合时，使用[共同 Dyall 分区的二阶与三阶原型](invariant/README.md)。下面只讨论逐态 SC-NEVPT2。

需要从分子输入算到微扰结束的时间时，见[单卡整程、CPU 复测和设备传输](FUSION.md)。本页保留原版固定归档的对照，用于区分微扰误差与两次独立 CASSCF 收敛的差异。

2026-12-21 在 [八例 CASSCF 输入](../casscf/stable/inputs/)上拆开检查两个问题。第一个问题是省掉完整四阶密度后能否保留相同的微扰能。第二个问题是外部轨道计算和活性空间投影各自何时值得交给 GPU。[算法、参数与文献](../../../../docs/gpu/nevpt2/README.md)给出具体的指标约定。

## 精度与覆盖范围

每个体系固定一份已收敛的 SA-CASSCF 归档，各后端逐根重新载入。[三个小体系](results/small.json)检查全部根，[三个中等体系](results/medium.json)检查基态，均用 CPU 分块、CPU 投影和单卡外部收缩分别对照原始 CPU。[RPSB6](results/rpsb6.json) 的 CAS(12,12) 基态用 CPU 投影、单卡外部收缩和[单卡加 Gram](results/rgram.json)对照原始 CPU。下表合并上述七个体系的 15 个根，每根三次对照。重复计时与额外验证不重复计数。

| 物理量 | 检查数 | 最大绝对偏差（Eh） | failed | abs_fallback |
|---|---:|---:|---:|---:|
| 输入参考能 | 45 | 0 | 0 | 0 |
| 相关能 | 45 | 7.70×10⁻¹³ | 0 | 0 |
| 逐态总能量 | 45 | 7.96×10⁻¹³ | 0 | 0 |
| 八扇区能量 | 360 | 1.03×10⁻¹² | 0 | 0 |
| 同一体系全部已测根的两两能隙 | 48 | 0 | 0 | 0 |

能量按 [1×10⁻⁹ Eh 绝对门限](../../../../docs/gpu/VALIDATION.md)逐项判定。零表示以输出的 17 位有效数字读回双精度数后差为零。相关能的微小差异会在加上参考能时舍入。能隙从两端未作显示舍入的总能量分别计算。SA-CASSCF 准备阶段核对了 RHF 与二阶优化的收敛标记。SC-NEVPT2 逐态能量没有振幅迭代。共用归档的对照无法判断两次独立 CASSCF 的轨迹或根排序是否相同。

最大分项偏差来自 RPSB6 的 `(+0)'`。该例原始 CPU 用 8 线程，三种优化路径均用 4 线程。其余六个体系总能量偏差均为零，分项最大偏差为 7.98×10⁻¹⁵ Eh。

[四苯乙烯](results/tpe.json)只比较了基态 CPU 投影与单卡，八项最大偏差为 2.66×10⁻¹⁵ Eh，总能量偏差为零。该报告的 `baseline` 是 `projected`。两端使用同一份 GPU CASSCF 归档，其余体系使用 CPU 归档。后续[原始 CPU 补测](TPE.md)中，同一 CPU 归档的基态微扰通过，独立收敛的融合单卡总能量超限，本次基态结果例外通过。五个仅测基态的体系均未核对微扰激发态。

### 完整张量和数值保护

- 噁唑只取一个积分方向时，A3t 的 Frobenius 偏差为 4.072×10⁻¹¹，超过 3.378×10⁻¹¹ 门限。活性积分与其转置的差范数为 1.767×10⁻¹³。保留两个方向后，四项均在原门限内，`failed=0`、`abs_fallback=0`。初次失败为 1 项。两次日志为实验目录中的 `cases/ox/verify.log` 和 `cases/ox/verify-dual.log`。
- 在[反式二苯乙烯](results/check_dz.json)、[萘](results/check_naphthalene.json)和[四苯乙烯](results/check_tpe.json)的基态运行中同时开启 `gpu_gram` 与 `verify`。每例在相同 CI 向量和积分上重新构造完整四阶密度，检查 3-RDM、双空穴密度、A3 和 A3t。12 个张量全部通过，`abs_fallback=0`，最大 A3t 偏差为 7.21×10⁻¹³。此处四苯乙烯的张量对照使用原始算法，能量对照仍以 CPU 投影为基准。三次运行额外构造四阶密度，均未纳入性能表。
- [行列式回归](checks/smoke.py)比较水分子的默认输入和同时设置 `frozen=false`、`nfrozenvirt=3`、`norm_thresh=1e-5` 的输入。10 次运行包括 CPU 构建收到 CUDA 请求时的回退、分块 7 的尾块、设备端 Gram 和完整四张量核对。两组总能量为 −76.020524950649659 和 −75.994525849090920 Eh。八项最大偏差为 3.47×10⁻¹⁷ Eh。
- 在富烯上串联 GPU RHF、自动选轨、CASSCF、保存参考态和两次 NEVPT2，原始 CPU 与设备端 Gram 的基态总能量同为 −231.43914472934972 Eh。重载后限制 `device_mib=1`，Gram 在 CPU 重算，外部扇区按宽度 2 流式执行，四个张量仍通过。日志在 `integrated_final/`。
- [外部五项](checks/check_external.cc)以独立标量循环检查 CPU 与 GPU，覆盖零相关闭壳层、对角权重、范数阈值、尾块、常驻和流式执行，七组输入最大偏差为 1.78×10⁻¹⁴。另检查非有限值和设备分配失败。[设备 Gram](checks/check_gram.cc)用四套显式指标循环对照，三阶矩阵与加权投影的最大 Frobenius 偏差分别为 1.18×10⁻¹⁴ 和 2.13×10⁻¹⁴，覆盖单方向、双方向和不足一个整块的尾部。

| 噁唑，双投影 | 3-RDM | 双空穴密度 | A3 | A3t |
|---|---:|---:|---:|---:|
| Frobenius 偏差 | 1.381×10⁻¹³ | 1.540×10⁻¹⁵ | 1.268×10⁻¹² | 1.591×10⁻¹² |
| 判定门限 | 1.242×10⁻¹⁰ | 1.542×10⁻¹¹ | 9.636×10⁻¹¹ | 3.378×10⁻¹¹ |

## 从计时判断优化重点

下表为基态的一次剖析，单位为秒。前四个时间列覆盖 NEVPT2 内部计算，最后两列仅比较五个无撇扇区。原始实现把八项合并计时，不能直接与最后两列比较。空项表示没有相应数据。各轮有并发编译或其他主机作业，绑核范围也有差异，不据此给出稳定加速比。

| 体系 | CAS | 已测根 / 全部根 | 相关闭壳层 / 虚轨道 / 辅助函数 | 原始 CPU | 分块 CPU | 投影 CPU | 单卡 | CPU 五项 | GPU 五项 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 富烯 | (6,6) | 3 / 3 | 12 / 90 / 558 | 1.59 | 1.22 | 0.81 | 0.75 | 0.122 | 0.220 |
| 环氧乙烷 | (6,7) | 3 / 3 | 6 / 214 / 496 | 6.60 | 3.85 | 1.53 | 1.54 | 0.211 | 0.231 |
| 水 | (8,8) | 5 / 5 | 0 / 49 / 139 | 14.08 | 8.82 | 0.55 | 1.19 | 0.004 | 0.141 |
| 噁唑 | (12,10) | 1 / 8 | 7 / 120 / 526 | 118.19 | 107.10 | 11.61 | 9.64 | 0.098 | 0.161 |
| 反式二苯乙烯 | (10,10) | 1 / 5 | 29 / 203 / 1256 | 143.89 | 120.92 | 31.49 | 13.51 | 5.458 | 0.428 |
| 萘 | (10,10) | 1 / 3 | 19 / 605 / 1408 | 317.80 | 134.42 | 80.81 | 35.98 | 26.377 | 1.279 |
| 四苯乙烯 | (10,10) | 1 / 3 | 57 / 685 / 2876 | — | — | 460.26 | 216.67 | 280.720 | 12.938 |
| RPSB6 | (12,12) | 1 / 3 | 54 / 380 / 2276 | 2920.88 | — | 155.44 | 290.99 | 27.475 | 3.430 |

[富烯三次独立进程复测](results/repeats.json)固定根 0 和逻辑核 4–7。原始 CPU、分块 CPU、投影 CPU、单卡的 NEVPT2 中位数分别为 1.145、0.391、0.292、0.459 秒。包含程序启动、载入归档和退出的中位数分别为 1.690、0.938、0.842、1.212 秒。这里的进程墙钟不含最初的 CASSCF 求解。这个规模优先尝试 CPU 投影。

### 同为 10 个活性轨道时的分界

[外部收缩复测](results/split.json)和[再加 GPU Gram](results/gram_split.json)共用同一 CUDA 构建、同一归档和逻辑核 4–7。每行每种方案为 3 次独立进程的中位数，单位为秒。三种方案均与原始 CPU 第一次计算逐项核对。所有报告的 `failed`、`abs_fallback` 均为 0。

| 体系与执行方式 | 密度构造 | 外部五项 | NEVPT2 | 含读档墙钟 |
|---|---:|---:|---:|---:|
| 噁唑，CPU 投影 | 1.281 | 0.043 | 3.279 | 3.953 |
| 噁唑，仅外部五项用 GPU | 1.335 | 0.148 | 3.514 | 4.191 |
| 噁唑，外部五项与 Gram 用 GPU | 0.550 | 0.016 | 2.511 | 3.216 |
| 反式二苯乙烯，CPU 投影 | 1.767 | 1.084 | 7.469 | 9.591 |
| 反式二苯乙烯，仅外部五项用 GPU | 1.746 | 0.369 | 6.873 | 9.086 |
| 反式二苯乙烯，外部五项与 Gram 用 GPU | 0.648 | 0.252 | 5.302 | 7.534 |

首次设备调用的代价会从外部阶段移到密度阶段，应同时看总时间。在这两组设备负载之间，单独迁移五项的净收益从负变正。两组的相关闭壳层、辅助函数和虚轨道数均不同，不能由此确定单一虚轨道数阈值。调度时可用辅助函数数乘以相关闭壳层和虚轨道对数的乘积，估算主导的 DF 乘加量。另计数据传输、可用显存和设备是否已初始化。活性部分还需用组态行数与压缩列数估算。

[富烯和噁唑的 GPU Gram](results/gram.json)另有各一次逐项对照。[RPSB6 的 GPU Gram](results/rgram.json)处理 226512 个 CSF、10440 个双激发列和 288 个加权列，显式设备缓冲为 240028416 字节。相对 CPU 投影的最大分项偏差为 4.44×10⁻¹⁶ Eh。单次 NEVPT2 用时 68.98 秒，密度阶段 31.45 秒，其中行块生成、传输与 Gram 合计 26.67 秒。仅外部五项用卡的那次密度阶段耗时 187.04 秒，同阶段在 CPU 投影那次耗时 86.99 秒。主机负载波动较大，需要固定资源再复测。

四苯乙烯的单卡计算中，Fock 与 DF 变换分别占 140.77 和 54.19 秒，合计占 NEVPT2 的 90%。这里继续加速五个无撇扇区最多省去该次的 12.94 秒。优先检查 Fock 半变换复用及主机三指标数据的传输。

## CASPT2 交叉验证

[共享生成器](../../../sequant_pass/mrpt/README.md)在 36 组输入上逐组检查 27 个输出块，最大绝对差 1.07×10⁻¹⁴。由同一版本的张量同时产生源项、范数和残差时，159 次二元收缩可静态消去 22 次，其中 6 次来自跨队列共享。这是单块计算图的操作数分析。实际迭代改变振幅时要重新判断可复用性。

上述检查对全部复用、禁用复用和限制缓存三种生成方案分别运行了一遍。三者均通过普通测试与 ASan、UBSan 检查。首次在进程跟踪环境内执行时，LeakSanitizer 无法在退出时检查泄漏，随后在无跟踪环境中完整重跑通过。

[分子检查](results/xms.json)对同一份富烯归档运行 SMITH 原始队列和 V2 队列。使用 XMS、SSSR、冻结核、0.2 Eh 虚移位和 1×10⁻¹⁰ 求解阈值。三态能量与三组能隙的最大绝对偏差均为 1.7053×10⁻¹³ Eh。归档修复前，批量 RDM 路径曾因行列式总数未恢复而发生内存错误。修复后两个队列均完成。新生成的联合队列尚未接入分子迭代。两种微扰方法各自对照其原始实现。

## 复现

基于 `3a54972` 和本次未提交改动。Xeon Silver 4310，单张 RTX 3090，驱动 535.309.01，CUDA 12.9，nvcc 使用 `-arch=native`。CPU 使用 MKL、OpenMP，编译选项包括 `-O2 -g0 -DNDEBUG`。除 RPSB6 的 8 线程原始 CPU 基线外，计入表中的 NEVPT2 进程各用 4 个主机线程。主机有其他作业，这一轮没有测量独占机器的吞吐上限或全进程峰值内存。

原始实验目录相对 `BAGEL_WORK` 为 `scratch/nevpt2.urqrE7hJ`。其中 `cases`、`ready` 保存准备与单次结果，`repeats`、`split`、`gram_split` 保存重复计算，`grams` 保存独立设备投影。分阶段开发的构建目录包括 `cpu2`、`cpu23`、`cuda23`、`cuda234` 和 `smith`。原始与分块运行早于归档修复，投影和单卡数据使用双方向版本。最新构建另做了水、富烯、噁唑、反式二苯乙烯与 RPSB6 的抽查。

按[构建说明](../../../../docs/gpu/DEVELOPMENT.md)准备 CPU、单卡构建。需要 CASPT2 时另用启用 SMITH 的构建。按[八例说明](../casscf/stable/README.md)准备 CSF 表。以下命令从源码根目录运行，`tables`、`cpu`、`cuda` 和 `smith` 分别指向表目录及三个可执行文件。用新目录保存运行，程序拒绝覆盖已有日志。

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export OMP_STACKSIZE=1G OMP_MAX_ACTIVE_LEVELS=2 OMP_WAIT_POLICY=PASSIVE
export OMP_PLACES=cores OMP_PROC_BIND=close MKL_DYNAMIC=FALSE OMP_DYNAMIC=FALSE
export CUDA_VISIBLE_DEVICES=0 I_MPI_FABRICS=shm I_MPI_PIN=0
bench=tools/gpu/research/nevpt2
lock="$BAGEL_WORK/.gpu0.lock"
work=$(mktemp -d "$BAGEL_WORK/scratch/nevpt2.XXXXXXXX")
opts=(--work "$work" --cases fulvene oxirane watertz)
python3 -B "$bench/bench.py" "${opts[@]}" --tables "$tables" --prepare "$cpu"
python3 -B "$bench/bench.py" "${opts[@]}" --tables "$tables" --run "$cpu" --backends reference blocked projected
flock "$lock" python3 -B "$bench/bench.py" "${opts[@]}" --tables "$tables" --run "$cuda" --backends cuda
python3 -B "$bench/bench.py" "${opts[@]}" --audit --output "$work/small.json"
python3 -B "$bench/checks/caspt2.py" "$smith" "$work/fulvene/ref.archive"
flock "$lock" python3 -B "$bench/checks/smoke.py" "$cpu" --cuda "$cuda"
```

- 其余输入使用 `--cases ox dz naphthalene --states 0` 或 `--cases rpsb6 --states 0`。复测用 `--repeat 3`，所有运行及复核命令均带该参数。可在新工作目录中链接已有的同一 `ref.archive`、`prepare.json`、`prepare.log` 及原始对照的 JSON、日志和元数据，再单独运行新的后端。需要核对四阶图时给 CPU 投影或单卡的运行和审计都加 `--verify`。例如，在 `verify_gram` 中使用 `--cases dz naphthalene --states 0 --backends cuda --gpu-gram --verify`，再单独用 `--cases tpe --states 0 --backends cuda --gpu-reference --gpu-gram --verify` 并在四苯乙烯的审计中加 `--baseline projected`。
- 四苯乙烯使用 `--cases tpe --states 0 --gpu-reference`，准备归档也用 CUDA 构建并持有设备锁。缺少完整原始 CPU 对照时只能用 `--audit --baseline projected --backends projected cuda` 核对实现间差异。默认审计要求原始 CPU 数据。开启设备投影时，在 CUDA 运行和审计中均加 `--gpu-gram`。
- RPSB6 的原始基线单独以 `OMP_NUM_THREADS=8 MKL_NUM_THREADS=8` 执行。两份报告分别使用 `--audit --work ready --cases rpsb6 --states 0 --backends reference projected cuda` 和 `--audit --work grams --cases rpsb6 --states 0 --backends cuda --gpu-gram`。原始基线 14 轮密度生成用时 1896.27 秒，全部密度阶段用时 1910.83 秒。
- `--run` 记录单次运行。`--audit` 再读各后端输入、收敛标志、实际执行路径、维数和未舍入结果。进程异常、未收敛、非有限值、缺失扇区、与请求不符的回退或超限均返回非零。结果中的 `all_roots` 和 `baseline` 标明检查范围。若只核查既有实验，先进入本次实验目录，再用源码中的 `bench.py --audit --work ready --cases fulvene oxirane watertz` 等命令复核。
- [四阶图检查](../../../sequant_pass/nevpt2/README.md)和[共享代数检查](../../../sequant_pass/mrpt/README.md)给出了生成与独立费米算符对照的命令。以下为审计与独立核测试，`build` 指含有 `bagel_config.h` 的 CPU 构建目录。

```bash
python3 -B "$bench/test_bench.py" -v
g++ -std=c++11 -O2 -fopenmp -DNEVPT2_CPU_ONLY -I. -I"$build" \
  "$bench/checks/check_external.cc" -lblas -o "$work/check_cpu"
"$work/check_cpu"
for op in external gram; do
  nvcc -arch=native -std=c++14 -O3 -I. "src/pt2/nevpt2/cuda/$op.cu" \
    "$bench/checks/check_$op.cc" -lcublas -o "$work/check_$op"
  flock "$lock" "$work/check_$op"
done
```
