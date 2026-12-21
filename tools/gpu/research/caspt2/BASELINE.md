# XMS-CASPT2 首轮 CPU 与单卡对照

2026-12-21，单进程、单张 24 GiB RTX 3090、4 个物理核、4 个 OpenMP 和 MKL 线程。设备锁在进程计时之外。各次运行独立启动，未挂分析器。使用 GCC 12、Intel MPI、MKL 和 CUDA 12.9，C++ 使用 `-O2 -g0 -DNDEBUG`。主机有其他任务，首轮对照及部分复测与其他核上的编译重叠。细小差异只作观察。生产入口和开关见[使用说明](../../../../docs/gpu/caspt2/README.md)。

[后续的 A1 常驻求解实验](RESIDENT.md)在相同的固定归档上轮换比较 CPU、下文的单卡实现和新增的残差常驻实现。下文保留第一轮数据和复现命令。

## 固定参考态的微扰时间

每例复用同一 CPU SA-CASSCF 归档和同一 CSF 表。三种配置均启用 SMITH V2、单态单参考收缩、虚位移 0.2、冻结核、`maxtile=24` 和 `thresh=1e-10`。旧版使用改动前的 CPU 程序。新版主机和单卡使用同一个 CUDA 构建，差别为两个微扰 GPU 开关。每种配置独立运行 3 次，轮换执行次序。下表为中位数，单位为秒。SMITH 包含 MO 变换、密度矩阵、分母、迭代与有效哈密顿量。进程墙钟还包含启动和加载归档。

| 体系 | 各态迭代步数 | 旧版 SMITH | 新版主机 | 新版单卡 | 旧版 / 单卡 | 进程墙钟，旧版 → 单卡 |
|---|---|---:|---:|---:|---:|---:|
| 富烯 SA3-CAS(6,6) | 8/8/9 | 0.90 | 0.81 | 0.77 | 1.17× | 1.43 → 1.42 |
| 环氧乙烷 SA3-CAS(6,7) | 13/16/16 | 4.15 | 3.97 | 2.66 | 1.56× | 4.75 → 3.37 |
| 噁唑 SA8-CAS(12,10) | 9/9/10/10/10/10/11/11 | 8.95 | 8.78 | 7.03 | 1.27× | 9.57 → 7.78 |
| 反式二苯乙烯 SA5-CAS(10,10) | 9/9/10/10/10 | 34.78 | 32.27 | 25.44 | 1.37× | 36.29 → 27.13 |

[前三例记录](results/perf/results.json)和[反式二苯乙烯记录](results/dzperf/results.json)含逐次计时、峰值 RSS、全精度终值、能隙、收敛残差与后端日志。富烯和环氧乙烷的 Gram 较小，留在 CPU。四例的子空间步骤全部使用 GPU。富烯的进程墙钟几乎不变。环氧乙烷的各态累计 solver 时间由 5.30 降至 1.34 秒。噁唑的 RDM 与分母阶段由 4.43 降至 3.62 秒。反式二苯乙烯每个态的子空间显式分配约 3.30 GiB。[单次先导测试](results/dz/results.json)保留在重复计时之外。

[行列式单独对照](results/det-ox/results.json)中，噁唑保留 36 个三阶密度面板，Fock 加权面板从 36 个减至 8 个。RDM 与分母从 31.67 降至 25.52 秒，SMITH 从 36.60 降至 30.26 秒。各测一次，最大态能量、能隙偏差分别为 4.27e-13、5.97e-13 Eh。该对照不包含原生 CSF 的收益。

## 精度、收敛与回退

- 四例固定归档按[验收规范](../../../../docs/gpu/VALIDATION.md)核对全部态和无序两两能隙，每例对照旧版首次结果。152 项态能量、352 项能隙的最大绝对偏差为 9.67e-13、1.37e-12 Eh，两类均为 `failed=0` 和 `abs_fallback=0`。新版最大最终残差 8.08e-11，低于 1e-10。
- 旧版每步只显示七位小数的残差并在不收敛时报警。新版另记录每态最终残差、收敛状态和 GPU 步数。默认 `smith_iter_energy=last` 下没有逐步的 XMS 本征能量与能隙，表中步数只作收敛诊断，未推算中间能量。正常三配置的各态迭代数相同，七位小数的共同未收敛残差差异为零。
- [三个体系的算子核验](results/verify/results.json)覆盖 62 个完整 D/F Gram 和 3,900 次子空间核对。后者包括重叠列、σ Gram 列、右端、两种范数及各扇区的向量。Gram 的 `failed/abs_fallback=0/0`，子空间为 `0/2`。这组诊断在首列改为分段取回前执行。核验模式用 CPU 推进子空间，正常模式的设备更新、重启与结束取回由重复计时独立核对。环氧乙烷三态均越过默认 10 列上限。
- [富烯残差对照](results/det-check/results.json)分别测试 Schur 检查、关闭 Schur 的完整八扇区检查和完整 RDM4F。所有终值通过，最大能隙偏差 2.02e-12 Eh。关闭 Schur 改变残差定义，显示的中间残差差异最高为 4.43e-5。
- [1 MiB 与纯 CPU 构建](results/limited/results.json)中，富烯 Gram 行块由 175 缩至 77，子空间因预算回到 CPU。无 CUDA 构建报告 `no_cuda`。[隐藏设备](results/nocard/results.json)时，CUDA 构建也能返回主机计算。负数、非整型预算及无效布尔值均在输入阶段报错。BAGEL 对这些异常仍可能返回退出码 0，检查器同时核对日志。
- [最终构建的环氧乙烷复验](results/reject/results.json)中，1 MiB 限制使 Gram 和子空间均回退。正常预算下，9 个 Gram 和 1,170 项子空间核验全部通过，均无绝对门限兜底。[独立子空间测试](results/check_subspace_final.txt)覆盖非整块长度、多次重启、非有限输入与越界保护，195 项数值检查中 `failed=0`、`abs_fallback=0`。[共享 NEVPT2 Gram 测试](results/check_gram_final.txt)也已通过。
- CPU TestSuite 的 `TEST_FCI/RDM34_CONTRACTIONS`、`TEST_FCI/RDM34F_BRA_BATCH` 和 `TEST_SMITH/CASPT2_Opt` 均通过。另用 LiF 虚位移梯度和非绝热耦合输入，分别启用 `full` 和 `diag_only`。打印的向量在十位小数下一致。这个检查没有提供未舍入的完整导数向量，不能作为 1e-12 导数验收。未测试多进程、设备执行中断、GPU 梯度或 GPU 非绝热耦合。

## CASSCF 单独计时

[五次交替复测](results/ref-2/results.json)使用相同的诊断驱动、轨道与 CI 阈值。每次分母更新的上传量包含一阶密度，按双精度数组长度由 8(2n²+a²) 减至 8(2n+2a²) 字节，n 为轨道数、a 为活性轨道数。完整 CASSCF 阶段没有稳定的大幅收益。

| 体系 | 宏步 / 微步 | 每次上传字节，旧 → 新 | 分母中位秒数 | CASSCF 中位秒数 |
|---|---|---:|---:|---:|
| 富烯 | 5 / 34 | 208224 → 2400 | 0.017 → 0.016 | 0.23 → 0.23 |
| 环氧乙烷 | 146 / 1472 | 846792 → 4464 | 0.581 → 0.563 | 6.92 → 6.90 |
| 噁唑 | 11 / 83 | 323424 → 3872 | 0.033 → 0.033 | 1.52 → 1.52 |

本轮改前与改后 GPU 的所有共同宏步、终值和能隙差均为零。30 次活性积分检查全部通过。[首轮独立 CPU 参考](results/casscf/results.json)另外覆盖每例 1 次 CPU 和新旧 GPU 各 3 次。相对 CPU，RHF、各态与能隙最大绝对差为 1.88e-12、8.76e-11、1.13e-10 Eh，终值和 18 次活性积分检查均无失败或绝对门限兜底。

独立 CPU 和新版 GPU 的迭代诊断如下。富烯无超限。噁唑有 9 个共同未收敛宏步的能隙超过诊断门限。环氧乙烷 CPU 用 137 个宏步、1,434 个微步，GPU 用 146 个宏步、1,472 个微步。三次对照各有 62–63 个宏步的态能量、104–105 个宏步的能隙超限，最大偏差分别为 0.00596 和 0.00652 Eh。改前 GPU 也有轨迹差异。中间步骤不用于判定收敛终值。

## 从 RHF 到 XMS 的独立求解

[整程复测](results/flow/results.json)使用启用 SMITH 的诊断程序，CPU 与 GPU 分别从分子几何开始。富烯和噁唑均满足 RHF、轨道、CI 与微扰的收敛标准。富烯 XMS 三态和三个能隙最大偏差分别为 1.08e-11 和 8.08e-12 Eh。噁唑八态和 28 个能隙分别为 8.07e-11 和 9.35e-11 Eh，终值均通过。噁唑的 10 个共同未收敛 CASSCF 宏步中，态能量超限 0 步，能隙超限 9 步，最大绝对差分别为 1.04e-10 和 1.18e-10 Eh。

[首次检查](results/pipeline/results.json)将富烯缺少原始 DF 积分核验行判为失败。SMITH 需要主机 DF，这次原始 DF 路径的变换、旋转、ERI 命中数均为零。[同一日志复核](results/pipeline/audit.json)保留 `raw_eri_checked=false`，独立验收终值。噁唑检查了全部 10,000 个活性积分。独立 CASSCF 检查仍要求完整的 ERI 核验行。

## 复现

实验目录为 `experiments/xms-AVd6AFm9`，相对开发环境的 `BAGEL_WORK`。原始日志、归档和诊断构建留在开发机。使用现有环境初始化编译器、库路径和单卡可见性。以下命令在项目根目录运行，输出到新目录。旧程序、测试归档和 CSF 表也可以分别用相同版本的 CPU 构建、[归档准备脚本](../nevpt2/bench.py)和[参考态输入](../casscf/stable/inputs/)重建。每例文件夹需有 `ref.archive` 与唯一的 `*.bgcsf`。

```bash
exp="$BAGEL_WORK/experiments/xms-AVd6AFm9"
prev="$BAGEL_WORK/scratch/nevpt2.urqrE7hJ"
bench=tools/gpu/research/caspt2
tables="$BAGEL_WORK/bench8-CQjGmW/tables"
old="$prev/smith/src/BAGEL"
exe="$exp/cuda/src/BAGEL"
out=$(mktemp -d "$BAGEL_WORK/experiments/xms-repeat.XXXXXXXX")
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
run=(flock "$BAGEL_WORK/.gpu0.lock" taskset -c 4-7 python3 -B)
versions=(--variant old="$old" --variant new="$exe" --variant gpu="$exe"
          --options 'gpu={"gpu_rdm":true,"gpu_subspace":true}')
"${run[@]}" "$bench/bench.py" "$prev/cases" "$out/perf" --csf --repeat 3 \
  --cases fulvene:3 oxirane:3 ox:8 dz:5 "${versions[@]}"
python3 -B "$bench/check_results.py" "$out/perf/results.json" --gram ox dz
"${run[@]}" "$bench/bench.py" "$prev/cases" "$out/verify" --csf \
  --cases fulvene:3 oxirane:3 ox:8 --variant old="$old" --variant verify="$exe" \
  --options 'verify={"gpu_rdm":true,"gpu_subspace":true,"gpu_verify":true}'
python3 -B "$bench/check_results.py" "$out/verify/results.json" --variant verify --gram fulvene oxirane ox
"${run[@]}" "$bench/bench.py" "$prev/cases" "$out/det" --cases fulvene:3 ox:8 \
  --variant old="$old" --variant new="$exe"
"${run[@]}" "$bench/reference.py" "$tables" "$out/reference" --cases fulvene oxirane ox \
  --variant base="$exp/probe-refsrc/probe" --variant new="$exp/probe-source/probe" \
  --cpu "$exp/probe-source/probe" --repeat 5
bash tools/gpu/research/build.sh "$exp/cuda" "$out/probe" probe
"${run[@]}" "$bench/pipeline.py" "$tables" "$out/flow" "$out/probe/probe" --cases fulvene ox
```

`bench.py` 和 `pipeline.py` 用同一组参数加 `--audit` 可复查原始输入与日志。用 `check_results.py` 指明预期的设备 Gram 覆盖范围，同时检查各态的 GPU 步数。未开启算子核验的计时中 `checked=0`。独立 CUDA 核验从项目根目录编译，链接时还需按开发环境提供 CUDA 和 GEMMul8 的库路径。

```bash
g++-12 -std=c++17 -O2 -I. "$bench/check_subspace.cc" "$exp/cuda/src/cuda_caspt2.o" \
  -lcudart -o "$out/check_subspace"
flock "$BAGEL_WORK/.gpu0.lock" "$out/check_subspace"
g++-12 -std=c++17 -O2 -I. "$bench/../nevpt2/checks/check_gram.cc" \
  "$exp/cuda/src/cuda_nevpt2_gram.o" -lgemmul8 -lcudart -lcublasLt -lcublas -o "$out/check_gram"
flock "$BAGEL_WORK/.gpu0.lock" "$out/check_gram"
```
