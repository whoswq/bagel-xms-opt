# XMS-CASPT2 分母、积分与 Schur 首尾计算

2026-12-21，单张 24 GiB RTX 3090，单个 MPI 进程，4 个物理核，OpenMP 和 MKL 各 4 线程。使用 GCC 12、Intel MPI、MKL、CUDA 12.9 和 FP64。[生产输入与回退条件](../../../../docs/gpu/caspt2/README.md)沿用上一版的三个开关。此轮未改 CASSCF 求解器。

## PT2 单独计时

[逐次结果](results/xms-perf/results.json)使用相同的 CPU SA-CASSCF 归档和单重态 CSF 表。CPU 为本轮纯 CPU 构建。上一版为[此前的常驻 GPU 版本](RESIDENT.md)。两组 GPU 均开启 `gpu_rdm`、`gpu_subspace` 和 `gpu_residual`。每例按三种顺序轮换，分别运行三个独立进程，取各组中位数。输入均为 SS-SR XMS，冻结核，虚位移 0.2，`auto_codegen=2`，`maxtile=24`，`thresh=1e-10`。未启用全量核验或外部分析器。设备锁的等待时间不计入性能。机器上有其他任务。

表中 PT2 时间取 `METHOD: SMITH`，含积分、RDM、分母、迭代和有效哈密顿量，排除启动、加载归档和 CASSCF。最后一列为带启动和归档读取的进程墙钟。单位均为秒。

| 体系 | 本轮 CPU | 上一版 GPU | 本轮 GPU | 上一版 GPU / 本轮 GPU | CPU / 本轮 GPU | 进程时间，上一版 GPU → 本轮 GPU |
|---|---:|---:|---:|---:|---:|---:|
| 富烯 SA3-CAS(6,6) | 0.89 | 0.61 | 0.53 | 1.15× | 1.68× | 1.26 → 1.18 |
| 环氧乙烷 SA3-CAS(6,7) | 4.47 | 1.55 | 1.41 | 1.10× | 3.17× | 2.28 → 2.15 |
| 噁唑 SA8-CAS(12,10) | 9.15 | 5.66 | 4.77 | 1.19× | 1.92× | 6.35 → 5.46 |
| 反式二苯乙烯 SA5-CAS(10,10) | 31.24 | 13.32 | 10.44 | 1.28× | 2.99× | 15.03 → 12.14 |

相对上一版 GPU，PT2 中位时间分别缩短 13.1%、9.0%、15.7% 和 21.6%。两种小活性空间的绝对差值分别只有 0.08 和 0.14 秒。

## 分段与数据传输

| 体系 | MO，旧 → 新 | RDM 加分母，旧 → 新 | 能量求解，旧 → 新 | 新 K2ext | 新 RDM 收缩与展开 | 新分母求解 |
|---|---:|---:|---:|---:|---:|---:|
| 富烯 | 0.16 → 0.23 | 0.06 → 0.06 | 0.34 → 0.21 | 0.148 | 0.006 | 0.029 |
| 环氧乙烷 | 0.34 → 0.35 | 0.12 → 0.14 | 0.98 → 0.82 | 0.193 | 0.024 | 0.071 |
| 噁唑 | 0.24 → 0.29 | 3.63 → 2.73 | 1.57 → 1.53 | 0.175 | 0.628 | 1.479 |
| 反式二苯乙烯 | 2.83 → 2.03 | 2.96 → 1.79 | 6.66 → 5.82 | 0.996 | 0.419 | 0.899 |

噁唑的主要收益来自 RDM 和分母。反式二苯乙烯的三个阶段分别节省约 0.80、1.17 和 0.84 秒。该例并发各态的残差与子空间累计耗时分别从 5.514 和 1.157 秒增至 6.222 和 1.466 秒。此次加速集中在迭代以外的工作，累计时间还会受并发重叠影响。

各列单独取中位数。MO 包含主机 Fock 和 K2ext，K2ext 包含两次主机变换及 GPU 对称秩更新、转置和下载。首个 CUDA 操作还承担上下文初始化开销。上一版通常在后续 RDM 或能量阶段首次使用设备，跨阶段比较时需考虑这项变化。RDM 加分母包括 CSF 缓存、收缩与展开、分母矩阵构建、存储和求解。只有本轮提供细分计时。`CASPT2_ITER_PROFILE` 的各态累计时间有重叠，不与墙钟相加。

- [分段试跑](results/xms-stages.json)增加计时后，噁唑的分母求解和收缩分别用了 2.33 和 0.87 秒，反式二苯乙烯的分母求解和 K2ext 分别用了 1.74 和 1.83 秒。此试跑仅作定位。早期 Nsight Systems 采集缺少匹配的导入器，未得到可用的内核汇总。
- [CSF Gram](../../../../src/smith/caspt2/cuda/rdm.cu)在同一个状态缓存中复用激发表、D/F 和工作区。显存不足时重新尝试单 bra 路径。主机按列展开规范化三对索引。噁唑的 Gram 主机到设备传输从 771,836,224 减至 201,815,704 字节，反式二苯乙烯从 564,840,520 减至 190,584,184 字节。小体系计时时 Gram 和小阶分母留在 CPU。
- [SS-SR 分母](../../../../src/smith/denom.cc)复用同一组 Fock 收缩，按列构造三重激发的重叠矩阵和工作矩阵。CPU 复用 LAPACK 临时空间。GPU 对两个大扇区做重叠对角化、投影、对称化和第二次对角化，再将变换矩阵写成 SMITH 行序。早期按矩阵阶数乘谱半径估计截断保护区，噁唑首个任务触发后会使后续任务全走 CPU。现在用整个重叠谱的二范数估计尺度，临界任务单独交回 CPU。物理截断仍为 10⁻⁹。
- [Schur 右端和回代](../../../../src/smith/caspt2/cuda/residual.cu)复用已有正向和伴随收缩。源项按原始块顺序留在设备，交换和分母在设备上处理，首列 σ 与右端在回传前合并。面板模式或额外空间不足时，CPU 可独立处理首尾两步。每步投影的小矩阵仍在主机求解。

## 物理量与迭代

每例以本轮 CPU 第一次运行对照另外八次。152 项态能量和 352 项两两能隙最大绝对差分别为 1.37×10⁻¹² 和 1.91×10⁻¹² Eh 以内，均低于 10⁻⁹ Eh，failed 和 abs_fallback 均为零。最终残差最大 8.08×10⁻¹¹ 以内。四组步数逐态为 8/8/9、13/16/16、9/9/10/10/10/10/11/11 和 9/9/10/10/10。各配置和各次重复均一致。共同未收敛步上显示的七位小数残差相同。末步能量模式没有逐步 XMS 能量和能隙。每轮两组 GPU 全部 198 步都在设备上求解。

[独立核验](results/xms-verify/results.json)使用优化前的 CPU 程序做基准，另跑本轮纯 CPU 和本轮 GPU。新 GPU 与原始 CPU 的 19 项态能量、44 项未舍入能隙最大绝对偏差均为 1.97×10⁻¹² Eh 以内。核验时也让小矩阵上卡，额外传输完整张量。此处耗时不参与性能比较。

| 核验对象 | 检查数 | failed | abs_fallback | 最大绝对范数误差 |
|---|---:|---:|---:|---:|
| 全部 K2ext 元素，含互为转置的块 | 4 | 0 | 0 | 3.81e−15 |
| D/F Gram | 82 | 0 | 0 | 3.26e−13 |
| 两次对称本征分解的矩阵重构 | 76 | 0 | 0 | 6.64e−13 |
| 七个 Schur 右端扇区及 aibj 回代 | 152 | 0 | 0 | 1.60e−17 |
| 每步七个 σ 扇区 | 1,386 | 0 | 0 | 6.63e−14 |
| 子空间投影、范数和更新 | 5,148 | 0 | 13 | 5.02e−14 |

[验收规范](../../../../docs/gpu/VALIDATION.md)允许近零结果采用绝对误差门限。分母重构核验分别对照输入重叠矩阵和投影后的对称矩阵，允许本征向量符号和简并空间基底不同。投影公式和最终变换另用解析算例检查。K2ext 对照使用同一份变换后的因子，前两次变换通过原始程序的终值另行检验。

[独立分母测试](results/xms-denom.txt)含满秩、降秩、正负谱及 32 列边界，核对谱、变换后的重叠及工作矩阵 12 项，另查零行和 4 次阈值及预算拒绝。[独立 Schur 测试](results/xms-residual.txt)含不等长非顺序物理块、整块与分块、首列更新、七个右端和回代，共 64 项及 8 次预算拒绝。两个测试的 failed 和 abs_fallback 均为零。共享 NEVPT2 Gram 实卡程序的输出与[此前检查](results/check_gram_final.txt)逐字节相同。CPU 回归通过 TEST_SMITH/CASPT2_Opt 和 TEST_FCI 的 RDM34_CONTRACTIONS、RDM34F_BRA_BATCH。计时及覆盖检查脚本的 6 个 Python 单测通过。

富烯在 [1 MiB](results/xms-budget/results.json) 下仅执行 GPU Gram。[600 MiB](results/xms-partial/results.json) 下 K2ext、Gram、分母及 25 步子空间使用 GPU，A1 残差回退 CPU，650 项子空间检查中有 2 项使用绝对门限。[隐藏设备](results/xms-hidden/results.json)和[纯 CPU 构建](results/xms-cpu/results.json)均回到主机。四例终值均通过。未注入设备执行中断，未将 GPU 路径扩展到梯度、非绝热耦合或多进程。

## 参考态独立收敛

[独立整程](results/xms-flow/results.json)由 CPU 与单卡分别从分子输入开始，各运行一次。表中分别列出三个方法的秒数，供核对两个阶段的边界。三个方法的收敛终值均通过，XMS 步数与固定归档一致。

| 体系 | RHF，CPU / GPU | CASSCF，CPU / GPU | PT2，CPU / GPU | CASSCF 宏步 / 微步 | XMS 最大态能量差 / 能隙差，Eh |
|---|---:|---:|---:|---:|---:|
| 富烯 | 1.62 / 0.59 | 0.65 / 0.26 | 0.82 / 0.45 | 5 / 34 | 1.07e−11 / 7.82e−12 |
| 噁唑 | 1.68 / 0.71 | 22.09 / 1.53 | 8.88 / 4.73 | 11 / 83 | 8.07e−11 / 9.34e−11 |

富烯没有共同未收敛宏步超限，未进入原始 DF 积分核验。噁唑 10 个共同未收敛宏步中，态能量超限 0 步、能隙超限 9 步，最大能隙差为 1.18e−10 Eh，与[上一版](RESIDENT.md)一致。噁唑全部 10,000 个活性积分通过，完整 Frobenius 误差为 2.13e−15。两例 CASSCF 宏步、微步数均相同。

## 复现

开发机的独立实验目录为 `experiments/xms2-nSNCaxh2`，保留了本轮程序、运行日志、分段试跑和收集限制记录。沿用[构建与归档约定](BASELINE.md)，以下命令从项目根目录执行，使用新的输出目录。

```bash
xp="$BAGEL_WORK/experiments/xms2-nSNCaxh2"
prev="$BAGEL_WORK/scratch/nevpt2.urqrE7hJ"
old="$BAGEL_WORK/experiments/a1-1FJjNqAa/cuda/src/BAGEL"
bench=tools/gpu/research/caspt2
cpu="$xp/cpu/src/BAGEL"
cuda="$xp/cuda/src/BAGEL"
out=$(mktemp -d "$BAGEL_WORK/experiments/xms-stages.XXXXXXXX")
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export OMP_STACKSIZE=1G OMP_MAX_ACTIVE_LEVELS=2 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0
export CUDA_VISIBLE_DEVICES=0 I_MPI_FABRICS=shm I_MPI_PIN=0
run=(flock "$BAGEL_WORK/.gpu0.lock" taskset -c 4-7)
cases=(fulvene:3 oxirane:3 ox:8 dz:5)
opt='{"gpu_rdm":true,"gpu_subspace":true,"gpu_residual":true}'
"${run[@]}" python3 -B "$bench/bench.py" "$prev/cases" "$out/perf" --csf \
  --cases "${cases[@]}" --variant cpu="$cpu" --variant initial="$old" --variant resident="$cuda" \
  --options initial="$opt" --options resident="$opt" --repeat 3
for v in initial resident; do
  python3 -B "$bench/check_results.py" "$out/perf/results.json" --variant "$v" --gram ox dz
done
"${run[@]}" python3 -B "$bench/bench.py" "$prev/cases" "$out/verify" --csf \
  --cases "${cases[@]}" --variant original="$prev/smith/src/BAGEL" --variant cpufinal="$cpu" \
  --variant resident="$cuda" --options 'resident={"gpu_rdm":true,"gpu_subspace":true,"gpu_residual":true,"gpu_verify":true}'
python3 -B "$bench/check_results.py" "$out/verify/results.json" --variant resident \
  --gram fulvene oxirane ox dz --extended
g++-12 -std=c++17 -O2 -I. "$bench/check_denom.cc" "$xp/cuda/src/cuda_caspt2_denominator.o" \
  -lcusolver -lcublas -lcudart -o "$out/check_denom"
g++-12 -std=c++17 -O2 -I. "$bench/check_residual.cc" "$xp/cuda/src/cuda_caspt2.o" \
  "$xp/cuda/src/cuda_caspt2_residual.o" -lcublas -lcudart -o "$out/check_residual"
"${run[@]}" "$out/check_denom"
"${run[@]}" "$out/check_residual"
bash tools/gpu/research/build.sh "$xp/cuda" "$out/probe" probe
"${run[@]}" python3 -B "$bench/pipeline.py" "$BAGEL_WORK/bench8-CQjGmW/tables" \
  "$out/flow" "$out/probe/probe" --gpu-residual --cases fulvene ox
```

沿用[显存与设备回退复测命令](RESIDENT.md)并换成本轮程序。对 `bench.py` 或 `pipeline.py` 的原命令附加 `--audit` 可复查同一批日志。
