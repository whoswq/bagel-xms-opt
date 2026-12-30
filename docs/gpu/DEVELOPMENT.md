# 编译、运行与数值比较

## 构建

从源码根目录运行。需要支持 OpenMP 的 C++ 编译器、MPI、匹配的 Boost（含 Serialization、Regex、Unit Test Framework）、MKL 和 Python 3.10 以上版本。CSF 表生成还需要 NumPy、SciPy 等[生成器依赖](../../tools/csf_table/)。根据环境设置 `BOOST_DIR`、`MPI_IMPL` 和 `ONEAPI_SETVARS`。不要将个人配置写入共享文件。

```bash
export BAGEL_WORK="${BAGEL_WORK:-$HOME/bagel-work}"
export BUILD_DIR="$BAGEL_WORK/builds/cpu" PREFIX="$BAGEL_WORK/install-cpu"
ENABLE_SMITH=1 ENABLE_CUDA=0 bash scripts/build_local.sh
export BAGEL_CPU_BINARY="$BUILD_DIR/src/BAGEL"
export BUILD_DIR="$BAGEL_WORK/builds/cuda" PREFIX="$BAGEL_WORK/install-cuda"
ENABLE_SMITH=1 ENABLE_CUDA=1 NVCCFLAGS="-arch=native" bash scripts/build_local.sh
export BAGEL_GPU_BINARY="$BUILD_DIR/src/BAGEL"
```

仅测 RHF、CASSCF 或 CC 系列可设置 `ENABLE_SMITH=0`。每种配置使用独立的构建和安装目录。CUDA 基础版需要支持 C++17 的 nvcc、cudart 和 cuBLAS，在配置前设置 CUDA 的 PATH、库路径和链接选项。配置会独立探测 cuSOLVER，检查 `src/Makefile` 的 `NVCCFLAGS`。若要使用 Ozaki II，构建 [GEMMul8](https://github.com/RIKEN-RCCS/GEMMul8) 的 INT8、双精度输入输出版本并导出 `GEMMUL8_ROOT`，另需 cuBLASLt 和支持 C++20 的 CUDA 编译器。异构设备交叉编译时显式选择目标架构。

```bash
NVCC_CCBIN=g++-12 make -C "$GEMMUL8_ROOT" -j8 BACKEND=cuda GPU_ARCH=auto \
  OPS="gemm syrk trmm" OZ2_BACKENDS=INT8 CORE_TYPES=double \
  CORE_UNDO_TRIPLES=double_double_double GEMM_TYPE_TRIPLES_REAL=d_d_d \
  GEMM_TYPE_TRIPLES_COMPLEX= SYRK_TYPE_PAIRS_REAL=d_d SYRK_TYPE_PAIRS_COMPLEX= \
  TRMM_TYPE_TRIPLES_REAL=d_d_d TRMM_TYPE_TRIPLES_COMPLEX= lib/libgemmul8.a
```

保持上游生成代码、`configure.ac`、`Makefile.am` 与分发文件一致。修改规则后再运行 `autoconf`、`autoheader` 和对应的 `automake`。使用 `make dist` 生成源码包。解包后再次配置，核对头文件、生成队列、辅助基和输入集。分别测试 CPU、原生 CUDA、cuSOLVER 和 GEMMul8，覆盖 SMITH 开关、增量和空目录构建，查看设备是否实际参与运算。

## 基态 CCSD(T)

沿用上面的 CPU 与 CUDA 构建，CC 不依赖 SMITH。原生 CUDA 构建可用 FP64，实际执行混合乘积需启用 GEMMul8。[方法说明](cc/FLOW.md)给出输入字段和内存边界。[程序](../../tools/ccbench/)从[独立清单](../../examples/gpu/ccsdt/suite.json)生成输入。以下命令在源码根目录运行，默认只运行 BAGEL 的 CPU、单卡 `fp64`、`accurate`、`fast`。去掉生成器的 `--check` 可更新对应头文件。

```bash
python3 tools/ccgen/ccsd.py --check
python3 tools/ccgen/ccsd.py --check --cost 32 119
mkdir -p .local/experiments/cc-check
for test in paired triples; do
  c++ -std=c++17 -O2 -I. "tools/ccbench/${test}_check.cc" -o ".local/experiments/cc-check/$test"
  ".local/experiments/cc-check/$test"
done
python3 tools/ccgen/triples.py --check
python3 -m unittest tools.ccbench.test_ccbench
python3 -m tools.ccbench --prepare --cases malondialdehyde --backend cpu fp64 accurate fast
python3 -m tools.ccbench --threads 8 --backend cpu fp64 accurate fast --repeat 3
python3 -m tools.ccbench --threads 8 --ccsd-only
python3 -m tools.ccbench --threads 8 --ccsd-only --cases nitrobenzene
python3 -m tools.ccbench --threads 8 --cases h2 hf
python3 -m tools.ccbench --threads 8 --ccsd-only --cases co2 ethylene watertz --batch
python3 -m tools.ccbench --threads 8 --cases co2 acetone --tiled --device-mib 512
python3 -m tools.ccbench --threads 8 --ccsd-only --cases co2 ethylene --backend cpu fp64 --tiled --host-mib 16 --device-mib 1
python3 -m tools.ccbench --threads 8 --ccsd-only --cases nitrobenzene --backend fast --tiled --device-mib 2304
```

- 默认每点每个后端在新进程中运行，整批共用 `.local/benchmarks/.ccbench.lock`，单卡另取设备锁。程序在调用者允许的 CPU 范围内每个物理核选一个硬件线程。可用 `taskset` 指定核集，先核对拓扑。CPU 任务单次超时 120 秒。
- 基准设置 `KMP_BLOCKTIME=1`。用 `report.json` 分别检查执行、收敛、CCSD 和 (T) 实际后端、精度和相对同轮 CPU 的能量差。只对覆盖要求且通过核验的结果计算中位数。新测量由负责人决定是否收录。
- `--cost O V` 给出稠密残差的理论 GEMM 操作数，包含缓存粒子梯图，乘加计两次。不含设置、重排、核验与访存。实际公式以 `CC_PLAN` 和 `CC_Z` 为准。[配对检查](../../tools/ccbench/paired_check.cc)与直接求和对照，覆盖两种遍历和不同尾块。[自旋检查](../../tools/ccbench/triples_check.cc)核验外层重复、两种打包顺序和 Fock 项。
- `--ccsd-only` 只生成 BAGEL 的 `ccsd` 方法。要求方法匹配、`triples=skipped` 且 `et=0`。按相同分子和基组比较相关能、总能与迭代数。`ccsd_s` 包含求解器设置、迭代和复核。稠密初猜计入 `transform_s`，分块初猜计入 `ccsd_s`。各自都要另报含 CPU RHF、变换和进程启动的墙钟。
- `--batch` 将同一后端的多个点合成一次进程运行，各点仍独立求解。用 `batches[].wall_s` 对比整批，不把启动成本平均摊到单点。CPU 超时限制作用于整个进程。
- `--tiled` 写入 `storage=tiled` 和 `scratch_dir=.`，每次运行在自己的目录中预留磁盘。使用 `CC_WIDE_PLAN` 和 `CC_WIDE_DIIS` 核对预算与文件分配，用 `CC_WIDE_LADDER` 核对梯图路径和残差驻留，用 `CC_WIDE_PRECISION` 看每档实际采用、拒绝和回退次数。显存预算只约束 CC 增量，设备路径从日志读取。只有 CCSD 和非零的 (T) 都有实际 GPU 乘积才算为 `hybrid` 覆盖。容量太小可能使某一阶段全部由 CPU 执行，须单列。
- 回退核验单独运行 `python3 -m tools.ccbench --threads 8 --cases co2 --device-mib 1`。该预算不足以容纳稠密 GPU 工作区。检查 `CC_FALLBACK`、`CCSD_T_FALLBACK` 和 `CC_RESULT`。三档请求均应回退到 CPU FP64，能量应与 CPU 对照一致。基准程序会因后端不匹配返回非零状态，这些样本不参与 GPU 计时汇总。

[分块乘法检查](../../tools/ccbench/wide_check.cc)与 CUDA 构建的对象文件链接，用合成矩阵核对行距、转置、累加、尾块和缓冲区复用。下例假定逻辑核 0–7 对应八个不同的物理核，运行前用 `lscpu -e=CPU,CORE,SOCKET` 核对，并检查设备空闲情况。

```bash
work=.local/experiments/cc-check
mkdir -p "$work" .local/benchmarks
cuda_build=$(dirname "$(dirname "$BAGEL_GPU_BINARY")")
cuda_root=$(dirname "$(command -v nvcc)")/..
extra=()
if grep -q '^NVCCFLAGS.*-DBAGEL_GEMMUL8' "$cuda_build/src/Makefile"; then
  extra=("$GEMMUL8_ROOT/lib/libgemmul8.a" -lcublasLt)
fi
g++ -std=c++17 -O3 -I. -I"$cuda_build" tools/ccbench/wide_check.cc \
  "$cuda_build/src/cuda_wide.o" -L"$MKLROOT/lib" -lmkl_intel_lp64 -lmkl_intel_thread -lmkl_core -liomp5 \
  -L"$cuda_root/lib64" "${extra[@]}" -lcublas -lcudart -o "$work/wide_check"
(
  set -e
  exec 8>.local/benchmarks/.ccbench.lock
  flock 8
  exec 9>"$BAGEL_WORK/.gpu0.lock"
  flock 9
  export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 KMP_BLOCKTIME=1
  export OMP_PLACES=cores OMP_PROC_BIND=close
  taskset -c 0-7 timeout -k 3 120 "$work/wide_check" >"$work/wide.log" 2>&1
)
```

## 基态 CC3

[闭壳层 CC3](cc/CC3.md)与 CCSD(T) 共用[清单](../../examples/gpu/ccsdt/suite.json)及 `tools.ccbench`。命令从源码根目录运行。先检查单卡和物理核空闲状态，设置 `DEVICE` 为选定的物理设备序号。下面以可用的六个物理核为例。可以在调用前用 `taskset` 限定整个脚本的核集。

```bash
set -e
mkdir -p .local/experiments
work=$(mktemp -d "$PWD/.local/experiments/cc3.XXXXXXXX")
cpu_build=$(dirname "$(dirname "$BAGEL_CPU_BINARY")")
cuda_build=$(dirname "$(dirname "$BAGEL_GPU_BINARY")")
c++ -std=c++17 -O2 -fopenmp -I. -I"$cpu_build" tools/ccbench/cc3_check.cc \
  -lblas -o "$work/check"
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 "$work/check"
c++ -std=c++17 -O2 -fopenmp -I. -I"$cpu_build" tools/ccbench/cc3_sigma_check.cc \
  -lblas -o "$work/response-check"
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 "$work/response-check"
nvcc -std=c++17 -O2 -arch=native -I. -I"$cuda_build" tools/ccbench/cc3_cuda_check.cu \
  -lcublas -L"$MKLROOT/lib" -lmkl_rt -o "$work/cuda-check"
nvcc -std=c++17 -O3 -arch=native -I. -I"$cuda_build" tools/ccbench/cc3_tensor_check.cu \
  -lcublas -o "$work/tensor-check"
mkdir -p .local/benchmarks
(
  flock 8
  flock 9
  CUDA_VISIBLE_DEVICES="$DEVICE" MKL_NUM_THREADS=6 "$work/cuda-check"
  CUDA_VISIBLE_DEVICES="$DEVICE" "$work/tensor-check" || test "$?" -eq 2
) 8>.local/benchmarks/.ccbench.lock 9>"$BAGEL_WORK/.gpu$DEVICE.lock"
python3 -B -m unittest tools.ccbench.test_ccbench tools.gpu.bench.eom_test
common=(--threads 6 --device "$DEVICE" --lock "$BAGEL_WORK/.gpu$DEVICE.lock")
small=(--cases co2 ethylene watertz ethanol --backend cpu fp64 fast --repeat 3)
python3 -B -m tools.ccbench "${common[@]}" "${small[@]}" --cc3 --output "$work/cc3"
python3 -B -m tools.ccbench "${common[@]}" "${small[@]}" --output "$work/control"
python3 -B -m tools.ccbench.compare_cc3 "$work/cc3" "$work/control" > "$work/pairs.json"
```

[配对程序](../../tools/ccbench/compare_cc3.py)检查运行清单、设备、绑核、构建信息及每一个实际输入。两端只允许方法名不同。它要求所有重复都执行成功、收敛、后端匹配，且 RHF 能量差不超过 $10^{-9}$ Eh。`wall_ratio` 是 CC3 和 CCSD(T) 两组完整进程墙钟中位数之比，`cc3_minus_ccsd_t_eh` 是配对总能差的中位数。检验同一方法跨实现的数值精度时，另看各自 `report.json` 中相对于 CPU 和原生 GPU 的误差。

扩展到其余四例时，把 `small` 换成 `(--cases c3h6 propane acetone malondialdehyde --backend fp64 fast)`，使用新目录。核对 `CC3_ROUTE`、`CC3_PROBE` 和 `CC3_SEARCH`，确认实际三激发路径与最终双精度验收。`feedback_s` 已包含在 `cc3_s` 内。CCSD(T) 的求解器总耗时为每次运行的 `ccsd_s+triples_s`。两者的整程墙钟还包括 CPU RHF、变换和进程启动。

比较两版单卡代码时，可将首四例的后端列表改成 `--backend fp64 fast`，对扩展四例也可加 `--repeat 3`。两版使用同一设备、物理核、输入和后端，分别保存独立进程的结果。检查 `CC3_TRIAL` 的选路、`CC3_PROBE` 的 `weighted_error` 和 `paired`。三激发空间非空时，`CC3_SEARCH` 的 `fp32_steps`、`fp64_steps`、`tensor_steps`、`reused_steps` 之和应等于迭代次数。整数首轮与增量更新分别至多一次、两次。核对 `CC3_TENSOR` 选路和回退，末轮必须保留原生 FP64。`rechecks=1` 对应相同振幅的双精度重算。提前退出搜索可以没有此记录。分别报告反馈、求解与整程时间，按同一方法的 FP64 结果核对能量。

以下命令分别用于小分子核验、批模式、有限显存和强制回退。最后一条预期返回非零，需查看三个 GPU 请求对应的 `CC_FALLBACK` 和 `CC_RESULT`。该轮仅核对回退后的 CPU FP64 总能。

```bash
python3 -B -m tools.ccbench "${common[@]}" --cc3 --cases h2 hf nh3 n2 h2co co2
python3 -B -m tools.ccbench "${common[@]}" --cc3 --cases co2 ethylene watertz --batch
python3 -B -m tools.ccbench "${common[@]}" --cc3 --cases co2 --backend cpu fp64 fast --device-mib 64
python3 -B -m tools.ccbench "${common[@]}" --cc3 --cases co2 --device-mib 1
```

[行列式检查](../../tools/ccbench/cc3_check.cc)包含零和非零单激发、重复指标及空三激发空间。[CUDA 对照](../../tools/ccbench/cc3_cuda_check.cu)以 18 组形状和工作区组合检查分组、补齐、分块乘法、最小预算和尾批。另强制检查单精度配对、预条件误差、紧阈值切换、停滞、越界回退及双精度复核。按[统一标准](#数值比较)分别检查单双激发残差的完整范数。标准 CPU 进程仍限时 120 秒。超时、后端不符和跨机器的数值诊断均不用于计算加速比。原始记录留在 `.local/`，由负责人决定是否收录。

本轮验证覆盖常规八例单卡 `fp64` 和 `fast`、四例同机 CPU 重复、六例独立方程对照以及批输入和容量回退。丙二醛的标准 CPU 运行超时，另作数值诊断。运行 `compute-sanitizer --tool memcheck` 和 `--tool initcheck` 时，将上面的 CUDA 测试作为目标程序。cuBLAS 12.9 的完整检查在创建句柄时报告一次 `cuCtxGetLimit` 参数错误，单独创建和释放句柄也能复现。该版本只检查设备内存时两项通过。系统 cuBLAS 12.0 的两项完整检查均通过。性能测量使用 12.9。

[整数乘法检查](../../tools/ccbench/cc3_tensor_check.cu)覆盖两个粒子项、零行、按行缩放、共享输入、非法数和工作区边界。退出码 2 表示当前设备或构建不支持该路径，需单列为跳过。CUDA 对照还包括增量预测的方向拒绝、次数上限与末次复核。对 `narrow_gemm` 和 `multiply` 分别抽查前四次内核启动的竞争与同步错误。

## EOM-CC3

使用[单重态 EOM 基准](../../tools/gpu/bench/eom.py)与[标准输入](../../examples/gpu/PARAMETERS.md#eom-cc3)。以下命令生成水的四根与单根输入。设置 `BAGEL_CPU_BINARY`、`BAGEL_GPU_BINARY`、`BAGEL_WORK` 和空闲的 `DEVICE`，按本机拓扑设置六个物理核的 `cpu_set`。单卡搜索对照将 `profile` 改为 `fast`，使用新目录，保留默认的分子、冻核和阈值。

```bash
set -e
mkdir -p .local/experiments .local/benchmarks
run=$(mktemp -d "$PWD/.local/experiments/eom-cc3.XXXXXXXX")
profile=fp64
cpu_set=6-11
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
export OMP_MAX_ACTIVE_LEVELS=2 OMP_STACKSIZE=1G OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=1
export I_MPI_PIN=0 I_MPI_FABRICS=shm CUDA_VISIBLE_DEVICES="$DEVICE"
args=(--cc3 --cases watertz --gpu-precision "$profile")
python3 -B -m tools.gpu.bench.eom plan "${args[@]}"
python3 -B -m tools.gpu.bench.eom prepare "${args[@]}" --out "$run/multi"
python3 -B -m tools.gpu.bench.eom prepare "${args[@]}" --single --out "$run/single"
(
  flock 8
  flock 9
  for suite in multi single; do
    for mode in gpu cpu; do
      bin="$BAGEL_CPU_BINARY"
      if [[ "$mode" == gpu ]]; then bin="$BAGEL_GPU_BINARY"; fi
      (
        cd "$run/$suite/watertz/$mode"
        rc=0
        /usr/bin/time -f 'wall_s=%e rss_kib=%M' -o time.txt \
          taskset -c "$cpu_set" "$bin" input.json >output.log 2>&1 || rc=$?
        echo "$rc" >exitcode
      )
    done
  done
) 8>.local/benchmarks/.ccbench.lock 9>"$BAGEL_WORK/.gpu$DEVICE.lock"
python3 -B -m tools.gpu.bench.eom compare "${args[@]}" --out "$run/multi"
python3 -B -m tools.gpu.bench.eom compare "${args[@]}" --single --multiroot "$run/multi" --out "$run/single"
```

基态 CC3 和 EOM-CC3 共用[三激发日志检查](../../tools/ccbench/__main__.py)。核对实际后端、非空三激发空间的工作区、反馈耗时、搜索与复核次数，以及整数试算是否选中。首轮整数反馈被拒绝并重算时，该步计入原生 FP64。

检查 [EOM-CC3 输出](cc/EOM_CC3.md#输出)，分别报告执行、RHF 与基态收敛、逐根残差、实际后端、能量差、激发阶段和整程时间。单根再与多根首根比较。水用独立的显式三激发右本征方程另行核验，富烯仅做单卡诊断。独立求解器对照、剖析和原始计时留在 `.local/`。本轮没有覆盖整个单重态清单，结果未收录。对 `oversized` 非空的体系，当前 CC3 驱动拒绝运行。

从 `EOM_CC3_INNER` 和 `EOM_ITER` 复核刷新次数、暂缓根数和模型步数。`EOM_CUDA` 区分基态缓存、整数分解和带频移的单精度响应。计时包含首轮试算。水的 CPU 与 GPU 能量、能隙及独立显式三激发对照通过。富烯用 `--cases fulvene`，对照同一构建的 `fast` 和 `fp64`。引入迭代预条件后，多根第二个激发能与更早版本的差异超过 $10^{-9}$ Eh，尽管两者都通过了各自的最终残差检查。求解收敛和版本间能量一致性分别判定。

整理三激发工作区后的回归覆盖 CO₂、乙烯和水的基态 CC3 与 CCSD(T)。使用上面的 `small` 命令，将算例设为 `--cases co2 ethylene watertz`、后端设为 `--backend cpu fp64 accurate fast`，各跑一次。另按上文做 CO₂ 的 1 MiB 回退检查。水的 EOM-CC3 分别运行单根、四根，对照 CPU FP64 与单卡 `fp64`、`fast`，省略 `--cc3` 可检查 EOM-CCSD。富烯仅运行单卡 `fast` 双根。整理前后按相同输入和精度核对，单次计时不用于判断加速，未收录。

固定振幅下运行[响应测试](../../tools/ccbench/cc3_sigma_check.cc)与[设备测试](../../tools/ccbench/cc3_cuda_check.cu)，构建命令见[基态 CC3](#基态-cc3)。CPU 测试检查最小响应工作区以及少一个双精度数时的拒绝。设备测试改变频率、方向和批宽，检查两级缓存、单精度范围、整数收缩和复核时绕过缓存。[求解器检查](../../tools/ccbench/eom_solver_check.cc)另测试非正交双根、缺少新方向时的频率更新、割线降秩、Olsen 约束奇异、暂缓与补算、简并轨道和受损的末次响应。编译与 EOM-CCSD 共用。

用[能隙工具](../../tools/gpu/bench/eom_gap.py)比较标准单根与已有 SS-SR XMS-CASPT2 能量作业。`xms` 指向含 `plan.json` 的目录。该工具按能量选首根，统一用 27.211386245988 eV/Eh 换算，输出 EOM 减 XMS 的差值。多根比较还要核对对称性和主导组态。水中两种 XMS 的第二、三根相对于 EOM 次序互换。跨方法差值不适用同一方法的精度阈值。

```bash
python3 -B -m tools.gpu.bench.eom_gap --cc3 --gpu-precision "$profile" --cases watertz \
  --eom "$run/single" --xms "$xms" --report "$run/gaps.json"
```

## DF-RI-ADC(2)

可用 `ENABLE_SMITH=0`。从仓库根目录使用[专用入口](../../tools/gpu/bench/adc.py)。完整驻留 RHF 需要 cuSOLVER 与 GEMMul8 构建。以下示例保留[标准物理输入](../../examples/gpu/PARAMETERS.md#df-ri-adc2)。先选定单个空闲设备，令 `DEVICE` 为物理序号。省略 `--cases` 时使用常规八例。每轮用新目录，CPU 与 GPU 可分开运行。`run` 可直接生成输入，也可检查并复用 `prepare` 生成的输入。仅测单卡时 `compare` 也传入 `--backend gpu`，此时精度为未配对。

```bash
out=.local/experiments/adc-pair
cases=(watertz fulvene ox oxirane)
python3 -B -m tools.gpu.bench.adc prepare --out "$out" --precision fast --cases "${cases[@]}"
systemd-run --user --scope -p MemoryMax=55500000000 -p MemorySwapMax=0 \
  python3 -B -m tools.gpu.bench.adc run --out "$out" --device "$DEVICE" --threads 4 \
  --precision fast --cases "${cases[@]}"
python3 -B -m tools.gpu.bench.adc compare --out "$out" --precision fast --cases "${cases[@]}"
```

在支持用户控制组的机器上，示例对整个作业设置 55.5 GB 主存硬上限。程序的 `memory_mb` 只限制 ADC 额外工作区。[公共运行器](../../tools/gpu/bench/run.py)在取得设备锁后独立计墙钟，ADC 另监测主进程 RSS，达到 58 GB 时终止作业。`exit.json` 记录主进程峰值 RSS、GPU 进程显存采样和绑核。显存采样可能漏过瞬时峰值。检查 `summary.json` 中 RHF 与 ADC 的实际后端、两个收敛条件、每根真残差、`ADC_PLAN` 与 `ADC_CUDA`。在 `report.json` 分别比较 RHF、相关能、MP2、逐根总能、激发能与所有态间能隙。只在同机同核、两端收敛、后端相符且能量达标时报告墙钟比。新结果均为未收录。

用另一个目录做小体系显式核验。在 `watertz` 的 ADC 块中加入 `"dump_df": "dump.bin"`，在输入目录调用对应的 BAGEL 程序并将输出存为 `run.log`。以下命令在仓库根目录使用 NumPy 和 SciPy 求解[自旋轨道矩阵](../../tools/gpu/bench/check_adc.py)，`dir` 指向该诊断目录。维数和根数取自同次计算的 `ADC_DIM` 和 `ADC_RESULT`。单独读取因子文件时需显式给出 `--o`、`--v`、`--q` 和 `--nroots`。诊断不计入整程性能。

```bash
python3 -B -m tools.gpu.bench.check_adc "$dir/dump.bin" --log "$dir/run.log"
python3 -B -m unittest tools.gpu.bench.tests.test_adc tools.gpu.bench.tests.test_check_adc
```

另用[固定向量检查](../../tools/gpu/check_adc.cc)验证完整与分块作用、压缩存储、主机暂存、算子对称性、双激发范数与频率导数的关系、简并根和失败退出。双列测试覆盖缓存和临时空间的调度边界、同能初猜、尾列、第二列非法范数和原生复核。使用已配置的构建目录和 LP64 BLAS、LAPACK。

```bash
c++ -std=c++17 -O2 -fopenmp -I. -I"$BUILD_DIR" tools/gpu/check_adc.cc src/adc/davidson.cc \
  -llapack -lblas -o "$out/check_adc"
"$out/check_adc"
```

[CUDA 固定向量检查](../../tools/gpu/check_adc_cuda.cu)覆盖整块、分块及尾块的交换和范数、复用前后的压缩回投以及带跨距的四种 GEMM 转置组合。令 `GEMMUL8_ROOT` 指向构建采用的安装目录，按本机构建选择主机编译器和归档路径。检查 `ADC_ACCEL` 的 `int8_calls`，若为零则只验证了原生回退。该检查不计入整程性能。

```bash
nvcc -std=c++20 -O3 -I. -DBAGEL_GEMMUL8 -I"$GEMMUL8_ROOT/include" -arch=native -ccbin=g++-12 \
  tools/gpu/check_adc_cuda.cu "$GEMMUL8_ROOT/lib/libgemmul8.a" -lcublasLt -lcublas -o "$out/check_adc_cuda"
CUDA_VISIBLE_DEVICES="$DEVICE" "$out/check_adc_cuda"
```

检查 `ADC_T_TEST` 的单列两个右端、双列四个右端及两种面板方向，核对 `ADC_PAIR_TEST` 两个不同能量下的回投与范数。这里的 FP32 搜索向量误差只用于诊断。整程仍要求每根原生 FP64 残差通过。比较[同轮双右端](adc/FLOW.md#同轮双右端)时使用各版本相同的多根输入，分开记录 `block_pairs`、`t_pairs`、`df_pairs`、`dense_pairs`、总作用次数和墙钟。`--single` 用于首根一致性检查，不能替代多根单列基线。

## EOM-CCSD

从仓库根目录调用 [EOM 专用入口](../../tools/gpu/bench/eom.py)。`plan` 和 `prepare` 默认使用[常规八例](../../examples/gpu/PARAMETERS.md#eom-ccsd)。预检中的 `oversized` 列出超过 LP64 的块，空列表只表示维度符合要求，仍须核算主存和显存。超出稠密索引限制的 `ovvv` 通过 DF 分块生成。整个 EOM 作业要求主存和显存容纳工作集，不启用磁盘卸载。下面依次运行四例的多根和单根回归，保留退出码、进程墙钟和峰值 RSS。两个二进制路径沿用[构建](#构建)设置。示例在 Bash 中执行。先确认设备空闲，按设备编号和物理核心拓扑设置 `card` 和 `cpu_set`。

```bash
python3 -B tools/ccgen/ccsd.py --check
python3 -B tools/ccgen/eom.py --check
python3 -B -m unittest tools.gpu.bench.eom_test tools.ccbench.test_ccbench
python3 -B -m tools.gpu.bench.eom plan --single
cases=(watertz fulvene ox oxirane)
mkdir -p .local/experiments
run=$(mktemp -d "$PWD/.local/experiments/eom.XXXXXX")
multi="$run/multi"
out="$run/single"
python3 -B -m tools.gpu.bench.eom prepare --out "$multi" --cases "${cases[@]}"
python3 -B -m tools.gpu.bench.eom prepare --single --out "$out" --cases "${cases[@]}"
card=0
cpu_set=0-3
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export OMP_MAX_ACTIVE_LEVELS=2 OMP_STACKSIZE=1G OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=1
export I_MPI_PIN=0 I_MPI_FABRICS=shm CUDA_VISIBLE_DEVICES="$card"
(
  set -e
  flock -n 9
  for suite in "$multi" "$out"; do
    for name in "${cases[@]}"; do
      for mode in gpu cpu; do
        bin="$BAGEL_CPU_BINARY"
        if [[ "$mode" == gpu ]]; then bin="$BAGEL_GPU_BINARY"; fi
        (
          cd "$suite/$name/$mode"
          rc=0
          /usr/bin/time -f 'wall_s=%e rss_kib=%M' -o time.txt \
            taskset -c "$cpu_set" "$bin" input.json >output.log 2>&1 || rc=$?
          echo "$rc" >exitcode
        )
      done
    done
  done
) 9>"$BAGEL_WORK/.gpu$card.lock"
python3 -B -m tools.gpu.bench.eom compare --out "$multi" --cases "${cases[@]}"
python3 -B -m tools.gpu.bench.eom compare --single --multiroot "$multi" --out "$out" --cases "${cases[@]}"
```

[方法说明](cc/EOM.md)给出各阶段的收敛和回退语义。检查 `report.json` 中的执行、收敛、后端、精度和耗时。按根序号核对全部激发能和总能，另按未舍入的总能形成包括基态在内的全部态对能隙。统一使用下文的[严格阈值](#数值比较)。两端在不同机器上运行时，给两条 `compare` 命令都加上 `--different-hosts`，分别保留耗时，跳过墙钟比。回退至 CPU 后仍可核对数值，但不计作 GPU 成绩。报告的 `accepted` 保持为假，等待负责人裁定。比较器只向新文件写入报告。重新核对时用 `--report` 指定新路径。

`matched`、`matched_host_vectors` 和 `matched_hybrid` 分别表示请求后端匹配、GPU 矩阵作用配主机 Davidson、两阶段均有设备分块乘法。要核对已有多根结果中的第一根，可在 `compare --single` 时加 `--multiroot "$previous"`。只选择两个目录中都有的算例。该选项只读取已有结果，不会额外计算激发态。

标准回归使用 `fp64`。单独试测混合精度时，使用新的输出目录，在 `prepare` 和 `compare` 同时传入 `--gpu-precision fast` 或 `--gpu-precision accurate`。CPU 仍用 FP64。报告的 `actual.eom` 按实际采用的混合乘积数区分原生与混合搜索，且要求末次复核使用 FP64。`--multiroot` 始终读取 FP64 参考。早期 FP64 日志缺少复核精度和向量位置字段，报告中 `verification` 为空。

[能隙比较入口](../../tools/gpu/bench/eom_gap.py)读取同一批单根结果和已有的 SS-SR XMS-CASPT2 能量作业。`xms_small` 和 `xms_large` 各指向包含 `plan.json` 的运行目录。各例应只匹配一条指定后端与样本编号的记录。核对标准输入、正常退出、实际后端与收敛情况后，才用最终能量重新计算能隙。保留原有态平均和 XMS 态相互作用空间。换算时统一取 27.211386245988 eV/Eh，差值为 EOM 减 XMS。没有完整能隙时工具报告缺项并返回非零。

```bash
python3 -B -m tools.gpu.bench.eom_gap --eom "$out" --cases "${cases[@]}" \
  --xms "$xms_small" "$xms_large" --backend gpu --sample 1 --report "$out/gaps.json"
```

下列独立检查使用已配置构建目录中的 `bagel_config.h` 及 LP64 BLAS 和 LAPACK。第一项对一般振幅做四点方向导数核验，覆盖缓存、Gram 分条和 DF 分条，另核对单激发对角元、预收缩和仅含单激发分量的初猜。第二项比较双电子模型的完整单重态 Hamiltonian 与 CCSD 基态和前三个激发根，覆盖子空间重启、投影共轭对、简并独立根和线性相关的重复根。[分块残差对照](../../tools/ccbench/wide_compact_check.cc)覆盖完整与压缩 oovv、主机重建与委托收缩。[DIIS 对照](../../tools/ccbench/wide_diis_check.cc)核对三角列权重、循环替换和精度重启。其余检查覆盖双向三角条带、分块 Jacobian 的压缩列、展开列和纯单激发初猜，以及最后一列与作用结果共享时的读写边界。

```bash
c++ -std=c++17 -O2 -fopenmp -I. -I"$BUILD_DIR" tools/ccbench/eom_sigma_check.cc \
  -lblas -o "$out/sigma-check"
c++ -std=c++17 -O2 -fopenmp -I. -I"$BUILD_DIR" tools/ccbench/eom_solver_check.cc \
  src/cc/solver.cc -llapack -lblas -o "$out/solver-check"
c++ -std=c++17 -O2 -fopenmp -I. -I"$BUILD_DIR" tools/ccbench/wide_diis_check.cc \
  src/cc/solver.cc -llapack -lblas -o "$out/diis-check"
"$out/diis-check"
for kind in wide_sigma wide_pairs wide_compact eom_memory; do
  c++ -std=c++17 -O2 -fopenmp -I. -I"$BUILD_DIR" "tools/ccbench/${kind}_check.cc" \
    -lblas -o "$out/$kind"
  "$out/$kind"
done
"$out/sigma-check"
"$out/solver-check"
```

在新的单根 CPU 诊断目录中，可用同例标准输入对照 `storage=tiled` 和保留自动调度、仅限制 `host_mib` 的输入。水的 10 和 18 MiB 分别检查积分变换与求解容量触发的切换，8 MiB 检查拒绝分配。富烯的 280 MiB 检查短子空间重启。核对 `CC_STORAGE`、两阶段 `mapped_bytes=0`、`CC_WIDE_DIIS disk_vectors=0 disk_bytes=0` 和末次 FP64 残差。分块日志应各有一份基态计划、激发态计划和 DIIS 记录，主存历史应含每级两列。水的单卡单根可分别用 `device_mib` 为 1、20、50 的输入核对 CPU 回退、主机向量与设备向量，以实际后端为准。限制内存的诊断单独记录，不替代标准回归。

[分块容量检查](../../tools/ccbench/eom_memory_check.cc)的 `--plan` 模式只构造计划。参数是 RHF 和主机安全预留之后交给 CC 驱动的增量预算，单位 MiB，与 `CC_DIM host_budget` 换算后一致。下例的 94208 MiB 仅用于演示。最小容量按最窄条带和最小搜索空间估计，实际条带与列数按给定预算选择。程序不会分配大张量。对每例再用 `min_host_mib` 和少 1 MiB 的预算检查边界。请分别检查 `ground_ok` 与 `eom_ok`，容量不足时保留该行并继续处理下一例。

```bash
python3 -B - <<'PY' | "$out/eom_memory" --plan 94208
from tools.gpu.bench.cases import CASES, DEFAULT
from tools.gpu.bench.eom import dimensions
for name in DEFAULT:
    d = dimensions(name, single=True)
    print(name, d['o'], d['v'], d['q'], CASES[name]['ao'])
PY
```

在已构建共享库的 CUDA 环境中，将[同一检查](../../tools/ccbench/eom_sigma_check.cc)编译为 CUDA 程序。它还会固定积分和振幅，逐个比较 CPU 与设备的 CCSD Jacobi 分子的完整方向导数和单激发对角元。核对 `GPU_SIGMA` 的归一化差和程序退出码。按构建环境选择兼容的主机编译器。

```bash
cuda_build=$(dirname "$(dirname "$BAGEL_GPU_BINARY")")
cuda_root=$(dirname "$(command -v nvcc)")/..
export LD_LIBRARY_PATH="$cuda_build/src/.libs:${LD_LIBRARY_PATH:-}"
nvcc -std=c++20 -O2 -arch=native -I. -I"$cuda_build" -I"$cuda_build/src" \
  -Xcompiler=-fopenmp -x cu tools/ccbench/eom_sigma_check.cc -o "$out/sigma-device" \
  -L"$cuda_build/src/.libs" -lbagel -L"$cuda_root/lib64" -lcublas \
  -L"$MKLROOT/lib" -lmkl_intel_lp64 -lmkl_intel_thread -lmkl_core -liomp5
flock "$BAGEL_WORK/.gpu0.lock" "$out/sigma-device"
```

[分块单卡检查](../../tools/ccbench/wide_action_check.cc)使用合成的对角虚轨道 DF 因子和非零双激发方向，逐项核对粒子梯图和 Z 的自旋迹。无参数时覆盖超过 65536 的求和轴与不完整尾块。可选的五个正整数依次为 `o v q ao host_mib`。大尺寸运行会实际写入所有计划中的搜索列、像和工作区，需先确认当前可用主存大于预算并留出系统余量。仅适用于检查分块设备计算，不能据此报告分子能量、收敛或正式耗时。

```bash
c++ -std=c++17 -O3 -fopenmp -I. -I"$cuda_build" tools/ccbench/wide_action_check.cc \
  -L"$cuda_build/src/.libs" -lbagel -lblas -o "$out/wide-action"
flock "$BAGEL_WORK/.gpu0.lock" "$out/wide-action"
```

## 最小任务和标准集

最小 CPU 任务只需 [水的分子和 RHF 输入](../../examples/gpu/watertz/input.json)前两块。以下命令在新进程中运行，不需要 CI 表。计算前设置上文的可执行文件变量。

```bash
python3 -m tools.gpu.bench list
python3 -m tools.gpu.bench run --cases watertz --method rhf --tasks energy --backend cpu
python3 -m tools.gpu.bench prepare --cases oxirane dz --method xms-caspt2 --tasks energy gradient nac --backend gpu
```

`prepare` 只展开 JSON。运行多参考任务时，按[参数表](../../examples/gpu/PARAMETERS.md)选用与活性空间匹配的 BGCSF01 表。例如下列命令为环氧乙烷生成表并测量两个后端。输出目录及设备锁默认位于本地工作区。指定 `--output` 时须使用尚不存在的目录。共享机器应设置同一 `BAGEL_WORK` 或传入同一个 `--lock`。

```bash
tables=.local/benchmarks/tables
mkdir -p "$tables"
OPENBLAS_NUM_THREADS=1 python3 tools/csf_table/generate_bgcsf.py --nelec 6 --norb 8 --out "$tables/cas6-8.bgcsf"
python3 -m tools.gpu.bench run --cases oxirane --method xms-caspt2 --tasks energy gradient nac --backend both --threads 4 --repeat 1 --tables "$tables"
python3 -m tools.gpu.bench audit --runs .local/benchmarks/runs
python3 -m tools.gpu.bench report --runs .local/benchmarks/runs
```

常规八例共用一份[清单](../../examples/gpu/suite.json)。`dz14`、`dpp16` 和[三苯甲基](#双重态自由基)仅在负责人明确点名时单独启动。`dz14` 使用同一个启用 cuSOLVER 的 `BAGEL_GPU_BINARY`，复用 `cas14-14.bgcsf`。例如已明确指定该例时，运行 `python3 -m tools.gpu.bench run --cases dz14 --method casscf --tasks energy --backend gpu --threads 4 --repeat 3 --tables "$tables"`。按 [CI 选路记录](casscf/CI.md#显存预算与逐态工作区)核对实际后端。`--wide-probe` 仅供复现先前的独立诊断。`--cuda-build` 指向构建目录时直接取其中的 `src/BAGEL`，不再编译独立驱动。

单独点名某一大空间算例的 XMS 能量时，选用下面对应的一条命令。构建需启用 CUDA、cuSOLVER 与 SMITH。前者可复用现有表，后者允许只给出表名。记录 `CUDA_CI_CAPACITY`、`CUDA_CI_ROUTE`、`CASPT2_ENERGY_CAPACITY` 与各态求解日志。预算拒绝的样本无能量、无可比计时。独立程序的历史耗时不能替代主程序计时。

```sh
python3 -m tools.gpu.bench run --cases dz14 --method xms-caspt2 --tasks energy --backend gpu --threads 4 --repeat 1 --precision fast --tables "$tables"
python3 -m tools.gpu.bench run --cases dpp16 --method xms-caspt2 --tasks energy --backend gpu --threads 4 --repeat 1 --precision fast --tables "$tables"
```

[主机选路](../../tools/gpu/research/casscf/checks/check_plan.cc)和[振幅预算](../../tools/gpu/research/caspt2/check_solver_budget.cc)可单独用 `c++ -std=c++17 -O2 -I.` 编译。单卡独立检查使用生产构建生成的 CUDA 对象和相同的 GEMMul8 链接选项。运行 [CI 自检](../../tools/gpu/research/casscf/checks/check_table_free_ci.cc)验证热启动、校正和拒绝条件。[密度对照](../../tools/gpu/research/caspt2/check_table_free_rdm.cc)以小表验证所有分量，用 `cas10-10.bgcsf --mixed` 抽查宽面板和不齐尾块。

单独点名 `dz14` 完整 XMS 容量验证时，可用同一张表与标准输入运行下列命令。只接受 GPU 联合任务，保留三态能量、指定态梯度和态对耦合。核对各阶段的主存、设备峰值、文件暂存、收敛和回退。单次完成仅证明该配置的容量。

```sh
python3 -m tools.gpu.bench run --cases dz14 --method xms-caspt2 --tasks energy gradient nac --backend gpu --threads 4 --repeat 1 --precision fast --tables "$tables"
```

方法可选 `rhf`、`rohf`、`casscf`、`xms-caspt2`、`sc-nevpt2`、`mrci`。CASSCF 和 XMS-CASPT2 可分别请求 `gradient`、`nac` 或联合求解。`--no-reuse-df` 可用于单独核对相邻阶段的积分交接。

### Li3 开壳层单点

用[独立脚本](../../tools/gpu/check_li3.py)从[同一输入](../../examples/gpu/li3/rohf.json)对照普通 CPU 和单卡 DF 单点。沿用上文的两个可执行文件和设备锁，默认四线程。每项各启动一个 CPU 和一个 GPU 进程，输出目录须为新目录。

```bash
mkdir -p .local/benchmarks
out=$(mktemp -d .local/benchmarks/li3.XXXXXXXX)
for method in rohf uhf; do
  for precision in fast accurate fp64; do
    python3 -B -m tools.gpu.check_li3 --method "$method" --precision "$precision" --output "$out/$method-$precision"
  done
  python3 -B -m tools.gpu.check_li3 --method "$method" --verify --output "$out/$method-check"
done
```

`report.json` 分列进程状态、收敛、占据数、实际调用、能量差、⟨S²⟩ 差和墙钟。三档常规任务核对 `scf=device`、RHF 精度阶段、传输量和收敛后参考态。在 Li₃ 上初猜后每次密度求值有两条 `CUDA_JK`，α 构建 J 和 K，β 只构建 K。快速档切换时同一轮会多求值一次。将每组的原生 FP64 和 Ozaki II 实际次数相加，Li₃ 每次求值有三次残差乘法，ROHF 每次轨道更新另有四次自然轨道乘法。按[驻留 HF 的选路规则](rhf/FLOW.md#驻留-hf-的精度)核对 `CUDA_SCF_ROUTE` 与 `product_probes`。Li₃ 的 138 阶方阵低于试算门槛，三档均应使用原生残差和自然轨道乘法。`fp64` 在所有规模上的试算和 Ozaki II 次数均须为零。单独的 `--verify` 走主机控制的 FP64 对照路径，核对积分、初猜和两套自旋 Fock，计时与驻留路径分开。⟨S²⟩ 用于判断自旋污染，不作能量精度判据。

### Li3 双重态基准

使用同版、启用 SMITH 的 CPU 和 CUDA 构建。显式指定 [li3_sa2](../../examples/gpu/li3_sa2/input.json)，常规八例保持不变。CPU 和单卡任务都用八个物理核心。在本机用 `lscpu -e=CPU,CORE,SOCKET` 确认分配的逻辑编号属于不同物理核心后再设置 `cores`。

```sh
cores=0-7
mkdir -p .local/benchmarks
out=$(mktemp -d .local/benchmarks/li3-sa2.XXXXXXXX)
mkdir "$out/tables"
OPENBLAS_NUM_THREADS=1 python3 -B tools/csf_table/generate_bgcsf.py --norb 12 --nelec 3 --nspin 1 --out "$out/tables/cas3-12-doublet.bgcsf"
taskset -c "$cores" python3 -B -m tools.gpu.bench run --cases li3_sa2 --method xms-caspt2 --tasks energy gradient nac --backend both --threads 8 --repeat 3 --precision fast --tables "$out/tables" --output "$out/joint"
taskset -c "$cores" python3 -B -m tools.gpu.bench workflows run --cases li3_sa2 --threads 8 --tables "$out/tables" --root "$out/workflows" > "$out/result.json"
```

单点使用 `--method rohf --tasks energy`，无须制表。多参考任务核对 `ROHF_RESULT` 的 5/4 占据和自旋、`guess.json` 的单占与补足来源、`CAS_RESULT` 中的两根。XMS 另核对三个冻结轨道与两条 `CASPT2_ENERGY_FULLPREC`。以 `CUDA_CAS_HANDOFF` 和 `CASPT2_GPU_FOCK` 判断设备交接。由 `CASPT2_STATE`、`CASPT2_LAMBDA_STATE`、`Z_NATIVE_RESIDUAL` 核实 T、λ 和 Z 的收敛与后端。D₁ 梯度和 D₀ 到 D₁ 的完整耦合按[数值比较](#数值比较)逐原子核查。

独立核验时复制生成的 GPU 导数输入，在内层 `forces.method[0]` 设置 `smith_opt.gpu_verify=true` 和 `csf_audit=true`。逐态查看[两扇区振幅](caspt2/AMPLITUDES.md#全部双占轨道冻结时的振幅)的完整 V2 残差和 Z 的行列式核验。核验与差分作业不参与计时。

检查梯度时从同一精度的能量任务另取四份诊断输入，只位移一个坐标。步长 $h$ 以 bohr 计，Å 输入按 `au2angstrom__` 换算。对第 1 态的未舍入能量取 $[8(E(h)-E(-h))-(E(2h)-E(-2h))]/(12h)$，与对应解析梯度分量比较。核实各点的活性空间、收敛和态次序。能量差分无法检验导数耦合。

### 双重态自由基

[两例](../../examples/gpu/PARAMETERS.md#双重态自由基)均使用启用 SMITH 的构建。沿用上文的八个物理核和表目录 `$tables`。下例按需运行 C₅H₅· 的 CPU 和单卡联合任务各一次。复测 GPU 三次时单独指定 `--backend gpu --repeat 3`。核对两个 `CASPT2_ENERGY_FULLPREC`、D₁ 梯度和 D₀–D₁ 完整耦合。

```sh
OPENBLAS_NUM_THREADS=1 python3 -B tools/csf_table/generate_bgcsf.py --norb 5 --nelec 5 --nspin 1 --out "$tables/cas5-5-doublet.bgcsf"
taskset -c "$cores" python3 -B -m tools.gpu.bench run --cases cp --method xms-caspt2 --tasks energy gradient nac --backend both --threads 8 --precision fast --tables "$tables"
```

**三苯甲基不参加日常回归。** 清单将 `trityl` 归为单独运行的 GPU 容量测试，排除在 `workflows` 之外。仅在明确点名时，参照[实测主存与显存](BENCHMARK.md#三苯甲基自由基)核对预算，用同一作业环境[检查批量整数乘法和 Gram](#检查批量整数乘法和-gram)，再单独复现三态能量。

```sh
OPENBLAS_NUM_THREADS=1 python3 -B tools/csf_table/generate_bgcsf.py --norb 11 --nelec 11 --nspin 1 --out "$tables/cas11-11-doublet.bgcsf"
python3 -B -m tools.gpu.bench run --cases trityl --method xms-caspt2 --tasks energy --backend gpu --threads 16 --repeat 1 --precision fast --tables "$tables"
```

### 重测独立 CASSCF

按[参数表](../../examples/gpu/PARAMETERS.md)准备常规八例及 `li3_sa2` 的 CSF 表，放入同一目录 `$tables`。沿用上文的物理核选择。CPU 的 RHF 使用补偿 DF，ROHF 使用常规 DF。每个进程都从几何起算，单卡复用 HF 的设备 DF。计时时依次运行两端，不同时构建或运行其他基准。

```bash
out=$(mktemp -d .local/benchmarks/casscf.XXXXXXXX)
taskset -c "$cores" python3 -B -m tools.gpu.bench run \
  --cases watertz fulvene ox oxirane dz tpe naphthalene rpsb6 li3_sa2 \
  --method casscf --tasks energy --backend both --threads 8 --repeat 1 \
  --precision fast --tables "$tables" --output "$out/runs"
python3 -B -m tools.gpu.bench audit --runs "$out/runs"
```

逐例核对 HF、轨道和 CI 的后端与收敛情况。分别报告进程墙钟、各阶段时间、宏步、微步和拒绝步数。以完整精度比较 HF 能量、所有根和所有态对能隙，另列算子检查。诊断任务单列，不替代原档位的样本。只有经负责人确认的结果进入[当前表](BENCHMARK.md#从几何到-casscf)。

### 七条流程的回归

[工作流核查](../../tools/gpu/bench/workflows.py)支持混合选择常规八例、`li3_sa2` 和 `cp`，按参考自旋分配 RHF 或 ROHF 单点，逐项执行[七条流程](IMPLEMENTATIONS.md#七条计算流程)和三档精度。每例共 21 次独立进程，沿用同一份输入参数和单卡锁。先按上文生成匹配的 CSF 表，设置 `BAGEL_GPU_BINARY`。下例沿用环氧乙烷的表。准备输入和运行须指定不同的新目录。

```bash
root=$(mktemp -d .local/benchmarks/workflows.XXXXXXXX)
python3 -B -m tools.gpu.bench workflows prepare --cases oxirane --root "$root/inputs"
python3 -B -m tools.gpu.bench workflows run --cases oxirane --tables "$tables" --root "$root/runs" > "$root/result.json"
python3 -B -m tools.gpu.bench workflows audit --cases oxirane --root "$root/runs" > "$root/recheck.json"
```

`prepare` 仅展开输入。`run` 按档和任务顺序运行，每个子目录可单独用 `report` 复查。`audit` 只读原始记录，也可只选已测体系中的一部分。子目录名的 `e`、`eg` 和 `egn` 分别表示能量、加梯度、再加耦合。缺计划、计算异常、未收敛、后端核验错误或导出不完整会记入 `errors`。导出文件按原十位小数格式与日志逐项核对，能量任务只有日志。结果默认 `accepted=false`。

- `stages` 对应各子目录 `summary.json` 中的 `coverage.stages`。区分 `cuda`、`cpu`、`mixed`、`skipped` 与 `unreported`。响应会话有设备调用仍可能含主机算子。T 和顺序 λ 要逐态核对残差作用，仅有设备子空间计数时只算部分加速。
- `vs_previous_task` 对照同精度下前一项任务共有的能量和梯度。`vs_accurate` 对照同一任务的高精度档。每阶段保留原比较器中比值最大的分量，未配对时省略。普通超限保留记录，需调查的偏差另标 `investigate`。有执行错误或需调查的偏差时命令返回非零。
- [配置核查](../../tools/gpu/check_backend_options.cc)也覆盖单根、越界和重复目标。[缓存生命周期测试](../../tools/gpu/research/caspt2/check_gradient_cache.cc)可用 `c++ -O2 -std=c++17 -pthread -I. tools/gpu/research/caspt2/check_gradient_cache.cc -o "$BUILD_DIR/check_gradient_cache"` 构建，直接运行即可。它检查引用变更、地址复用、活性 Fock 与回变换的一次性交接。

### 单卡精度对照

[三档精度](common/PRECISION.md)共用同一组模型参数。`fast` 为默认档，`accurate` 为 GPU 数值参照，`fp64` 用于核对原生双精度路径。以下 Bash 命令沿用上文的环氧乙烷 CSF 表，在同一构建、设备和线程数下分别运行并比较能量、梯度和导数耦合。

```bash
mkdir -p .local/benchmarks/runs
out=$(mktemp -d .local/benchmarks/runs/precision.XXXXXXXX)
common=(--cases oxirane --method xms-caspt2 --tasks energy gradient nac --backend gpu --device 0 --threads 4 --repeat 1 --tables "$tables")
python3 -B -m tools.gpu.bench run "${common[@]}" --precision accurate --output "$out/accurate"
python3 -B -m tools.gpu.bench run "${common[@]}" --precision fast --output "$out/fast"
python3 -B -m tools.gpu.bench run "${common[@]}" --precision fp64 --output "$out/fp64"
python3 -B -m tools.gpu.bench report --runs "$out/fast" --gpu-reference "$out/accurate"
python3 -B -m tools.gpu.bench report --runs "$out/fp64" --gpu-reference "$out/accurate"
```

`--runs` 和 `--gpu-reference` 各指向单个运行目录，方法与任务集合必须相同。报告按体系取首个通过运行、收敛和后端核验且无待排查算子偏差的 `accurate` GPU 样本，对照每个可用 GPU 样本。跨档差异写入待测目录的 `gpu-differences.csv`，同批对照仍在 `differences.csv`。需主动排查的偏差会使报告命令返回非零，原始测量予以保留。

- RHF 核对 `CUDA_METRIC` 实际路径、`CUDA_CHOLESKY` 或 `CUDA_SPECTRAL` 的秩和初末缺陷、`CUDA_SCF_PHASE` 的顺序及 `CUDA_SCF_PRECISION` 的末期复核次数。CASSCF 核对 `CUDA_CAS_PHASE`、`CUDA_CAS_USAGE` 各阶段的模数和实际调用数。
- 对照 `CASPT2_GPU_REQUEST` 与 `CASPT2_GPU_ITERATION`，分别查看 T 和 λ 的初期与校正阶段调用次数。K2ext、Z 和 NEVPT2 核对 `CASPT2_GPU_K2EXT_PLAN`、`CAS_RESPONSE_Z_PAIRS` 和 `NEVPT2_GEMM`。某阶段可完全回退至 FP64。
- 比较耗时前核对 RHF、AVAS、CASSCF 宏步、微步、拒步、CI 工作量、各态残差及各右端迭代数。[CASOPT_PROF](../../src/casopt/profile.h) 的 `complete` 包含半正则化，排除 RHF、AVAS 和进程启动。`macro_sum` 只计宏迭代，`micro` 包含 `hvp`。遇到不同收敛解时先核对活性子空间和态的对应关系。

### SMITH 导数图核验

用 [CSF 容量预检](../../tools/gpu/research/caspt2/csf_capacity.py)读取 BGCSF01 头、变换行尾和文件长度，检查[原生 CI 的元素上限及设备工作区](caspt2/RESPONSE.md#大活性空间的容量预检)。此操作不加载整表，不启动电子结构作业。下例沿用上方环氧乙烷的表。

```bash
python3 -B tools/gpu/research/caspt2/csf_capacity.py "$tables/cas6-8.bgcsf" --states 3
python3 -B -m unittest tools.gpu.research.caspt2.test_csf_capacity
```

预检中的 `ci_workspace` 按主机单进程的 FP64 元素预算给出完整与分块下限。`device_index_checks` 只检查常规设备布局，`streamed_dimension_checks` 只检查备用布局的尺寸。分配前另查图、工作区和实时余量。不要相加不同阶段的字节数来估计整程峰值。

`projection_examples_bytes` 估算下方独立程序的设备用量。分行 CI 取两个右端、direct4 和 Fock，按展开布局且不额外缩短外层块。传入 `--rdm-tile` 加上实测的行块大小可另算三个 RDM 面板与完整 CSR 的工作区。该选项仅用于算术核对，不参与作业调度。

[并发预算核验](../../tools/gpu/research/caspt2/check_solver_budget.cc)只需 C++17。检查显式上限、保留量、单组与多组边界和大尺寸饱和。[逐态缓存核验](../../tools/gpu/research/caspt2/check_rdm_window.cc)与下述主机 CI 测试链接相同的 SMITH 库。小表用合成的三个 CI 根与对称 Fock，逐项核对每个态对正反两个方向的 RDM1–3、对角 RDM4F 和未生成 F 面板的拒绝行为。`--gpu-verify` 还需逐条检查 `CASPT2_GPU_RDM` 的 `backend=cuda`、`checked` 和 `failed`，避免将回退当成设备核验。设备调用均需持有单卡锁。

```bash
c++ -O2 -std=c++17 -I. tools/gpu/research/caspt2/check_solver_budget.cc -o "$BUILD_DIR/check_solver_budget"
"$BUILD_DIR/check_solver_budget"
OMP_NUM_THREADS=1 "$BUILD_DIR/check_rdm_window" "$tables/cas6.bgcsf"
OMP_NUM_THREADS=4 "$BUILD_DIR/check_rdm_window" "$tables/cas6-8.bgcsf"
"$BUILD_DIR/check_rdm_window" "$tables/cas6-8.bgcsf" --gpu-verify
```

可将独立生成的 14 电子 14 轨道单重态表传给同一程序。普通小表模式同时保留对照数据，限八轨道以内。大表用不同进程分别测量，预留足够的主机和设备余量。

- `--full-cache` 只建立全部参考态的主机缓存，输出 `RDM_FULL_PASS`。
- `--large` 依次建立并释放一个双面板和两个三面板窗口。检查 CI 往返和 CSR 独立求和抽样。`roots_and_window_bytes` 不含表、CI 行列式列、临时量及输出。
- `--contract` 还会为一个 bra 计算对角和一个跃迁的 RDM1–3 及对角 RDM4F。对最后一对指标求迹并除以 $N_e-2$ 或 $N_e-3$，分别对照二阶密度和三阶密度的 Fock 收缩。大表不重算完整主机 Gram，必须结合 `RDM_WINDOW_PASS` 和 `CASPT2_GPU_RDM` 判断。这里只运行固定输入算子，不涉及分子轨道优化或完整导数。

[主机 CI 行分块](../../tools/gpu/research/caspt2/check_ci_rows.cc)链接启用 SMITH 的同版库。[设备投影](../../tools/gpu/research/caspt2/check_ci_stream.cc)、[分块 RDM](../../tools/gpu/research/caspt2/check_rdm_tiles.cc) 和 [Z 响应](../../tools/gpu/check_response.cc) 使用同一 CUDA、SMITH 和 cuSOLVER 构建的配置头与库，按下文响应核验方法链接。生成独立测试程序后在单卡锁下运行。以下例子需要已有的八电子八轨道和十电子十轨道单重态表。

```bash
OMP_NUM_THREADS=1 "$BUILD_DIR/check_ci_rows"
OMP_NUM_THREADS=4 "$BUILD_DIR/check_ci_rows"
"$BUILD_DIR/check_rdm_tiles"
"$BUILD_DIR/check_response"
"$BUILD_DIR/check_response" "$tables/cas8.bgcsf"
"$BUILD_DIR/check_ci_stream" "$tables/cas10-10.bgcsf"
"$BUILD_DIR/check_ci_stream" "$tables/cas10-10.bgcsf" --mixed
"$BUILD_DIR/check_ci_stream" "$tables/cas10-10.bgcsf" --rdm
```

后四条可传入更大的单重态表，核对压缩图与原表、单双方向 Z 作用、双列 CI 投影含 Fock 和 direct4、三列组 RDM 的全长收缩。`--mixed` 使用同一组合成权重和直接参考，允许对内层块试选混合精度，实际命中查 `slab_int8`。RDM 参照只遍历已知非零的合成 ket 行。日志分别查 `CAS_RESPONSE_Z_STREAMED`、`CAS_RESPONSE_CI_ROWS`、`streamed` 和 `sliced_csr`。这些是固定输入算子核验，无分子自洽或导数求解。独立分子核验可启用 `gpu_verify`，按 `CASPT2_GPU_LAMBDA_SOURCE` 核对采用、误差和回退。整程计时保留原始标准输入。

[CI 权重核验](../../tools/gpu/research/caspt2/check_ci_fold.cc)按文件头编译，传入 `--large` 检查 direct4 末段。下述 CUDA 核验的 [residual](../../tools/gpu/research/caspt2/check_residual.cc) 同时检查七扇区重排、越界拒绝、交换项合并与分批回退。用 [check_response.cc](../../tools/gpu/check_response.cc) 检查临时 Z 预算能否恢复，以及两个方向合算与逐方向作用的一致性。

整程比较记录[阶段预算](common/MEMORY.md#xms-联合导数的显存预算)的 `CAS_RESPONSE_PHASE`、`CASPT2_GPU_BUDGET` 以及 `airs_flat`、`device_layout`、预收缩构造次数和各目标的真残差。用 `CASPT2_GPU_SERIAL` 对照大批次的计划字节与可用显存，再查 `CASPT2_GPU_DENSITY` 和 `CASPT2_GPU_DECI` 的实际乘积数及回退原因。`CAS_RESPONSE_Z_WORKSPACE` 给出预算变化，进程峰值另按采样记录。独立核验时还应检查 `CASPT2_GPU_RESIDENT_AUDIT` 和 `CASPT2_GPU_SCHUR` 的检查数与失败数。

用 `schur_borrow` 对照 T 与 λ 的 `init_update`、`final_red`，联合正向和伴随用 `schur_joint` 和 `exec_q`。设备回变换还要查 `lambda_final` 和 `expansion_s`。顺序 λ 省去的回传量为各 `sigma_saved_rows` 之和乘 8 字节，`lambda_summary` 记录是否在设备计算末态分扇区点积。`slab_probes` 和 `slab_int8` 分别统计分块 CI 试算和实际采用次数。用 [check_deci_join.cc](../../tools/gpu/research/caspt2/check_deci_join.cc) 核对多个活性块的输出和失败回退。按 `CASPT2_GPU_CI_PLAN` 和实际 `graph`、`joined` 记录区分计划与执行。两阶段之间可双向移动工作，比较时同时列出相关密度、CI 导数求值及二者合计。最终 direct4 与 CI 投影另列。响应侧看 `CAS_RESPONSE_Z_GRAM`、`CAS_RESPONSE_Z_FULLZ` 和 `z_fullz_density`。报告的 `stages_s` 保留 `ZCASSCF_PROFILE.trial.first`、`ZCASSCF_PROFILE.orb.fullz` 等子项，均已计入 `apply`。

[检查脚本](../../tools/sequant_pass/v2/check_deci.sh)使用已分发的 V2 类型表。只核对设备计划和投影内核需要 C++17 和 Python。要同时从原始 `deci2q` 生成类型表，再用 C++20 和 nlohmann/json 构建 V2 编译器后将路径传给脚本。已包含多条运行路径的 `deciq` 以分发的类型表为输入。正常构建不运行生成器。

```bash
bash tools/sequant_pass/v2/check_deci.sh
c++ -std=c++20 -O1 tools/sequant_pass/v2/main.cpp -o .local/sequant_smith_opt_v2
bash tools/sequant_pass/v2/check_deci.sh .local/sequant_smith_opt_v2
python3 -B -m unittest discover -s tools/gpu/bench/tests
```

设备锁下的 [CUDA 核验](../../tools/gpu/research/caspt2/check_cuda.sh)包含重排、跨任务复用、显存受限时的锁页映射和流内回调。按 [check_density.cc](../../tools/gpu/research/caspt2/check_density.cc) 文件头链接同一次构建，传入 `--large` 可加测较大分块。用 [check_response.cc](../../tools/gpu/check_response.cc) 核对多列 CI 投影和 direct4。独立图核验打开 `gpu_verify`，检查 `CASPT2_GPU_DECI_CHECK`。合批和性能测试使用标准输入，分别对照改动前同档和当前高精度档的完整能量、梯度和耦合。

在同一设备、精度和输入下对比导数图。用 `check_deci.cc` 验证 2、4、6 项分组与逐项点积一致，并覆盖映射回退。用 `check_response.cc` 检查组态尾块、重复使用同一地址的不同权重及完整面板。检查 `CAS_RESPONSE_CI` 的 `probes`、`int8_calls` 和 `CASPT2_GPU_DENOM` 的 `solved`、`failed`。独立核验时分母按重构对称矩阵的误差判断，允许简并空间中本征向量旋转。[分母检查](../../tools/gpu/research/caspt2/check_denom.cc)另对 SS-SR 和 [MS-MR](caspt2/FLOW.md#ms-mr-的耦合分母) 检查谱、基变换和截断边界。MS-MR 还用非对称输入验证下三角约定，并独立核对 $Z=YS$。

剖析与整程计时分开。量化设备空档时合并 CUDA 核、复制及清零的重叠区间，报告首末活动间的覆盖率和最长空档。线程块数和三角区域有效列比例只说明启动布局。判断线程束内活跃线程比例需要设备性能计数器。

### 用单卡测量生成 V2 计划

选择一个完成了驻留参考与合批导数图的标准样本，`sample` 指向有 `input.json` 和 `run.log` 的目录。在相同设备锁、线程数、运行库和内存限制下用相同输入重放，另存 Nsight Systems 的 CUDA 时间线。用 `nsys export -t sqlite` 导出到 `trace` 指定的 SQLite 文件。每个文件只放这一个单卡作业。以下命令复用上节的编译器，在独立目录搜索布局，不改动分发的类型表。

```bash
work=$(mktemp -d .local/v2-profile.XXXXXXXX)
mkdir -p "$work/plans" "$work/gen"
python3 -B -m tools.sequant_pass.v2.gpu_profile "$sample" "$trace" > "$work/device.json"
python3 -B tools/sequant_pass/v2/export_dag_json.py --queue mscaspt2_deci2q --out-dir "$work/dags"
.local/sequant_smith_opt_v2 --gpu-profile "$work/device.json" --v2-dir "$work" --gen-dir "$work/gen" mscaspt2_deci2q
```

[代价模型](caspt2/FLOW.md#收缩代价模型)使用冻结核扣除后的闭壳层数、活性和虚轨道数、标准分块、实测吞吐和启动时间。离线规划取各批可用预算的最小值，主机链路取双向有效带宽中的较低值。生成的 `trace` 汇总活动区间并集。若记录含 CUDA Runtime 调用，则把无设备活动的时间按是否有主机线程进入 Runtime 分开，无法仅据此确定 CPU 正在执行的函数。`graph` 汇总逻辑工作量，`stages_s` 保留日志分段。时间线和实测墙钟来自两次独立执行。应核对输入和迭代数，避免将并发或嵌套段重复相加。未传入设备文件时生成器保留 CPU 代价函数。

另用 `CAS_RESPONSE_CI_ACTION` 和 `CAS_RESPONSE_CI` 核对投影复用及真实采用的模数，用 `CASPT2_GRAD_DF_CHECK` 的完整矩阵差与尺度检查活性投影。快速档大乘积试选 14 模，高精度档试选 20 模。图日志 `candidates` 按整项计，`probes` 按新形状计，`int8_calls` 按采用的分段计。三个计数的单位不同。用 `CAS_RESPONSE_BATCH`、`CASPT2_LAMBDA_STATE` 和 `Z_NATIVE_RESIDUAL` 区分临时区挤占与求解方式变化。

### 核对默认白化

[白化测试](../../tools/gpu/research/check_cholesky.cu)沿用 CUDA 构建的编译选项和 GEMMul8 静态库。用 `nvflags` 指定本次构建的 NVCCFLAGS，`gem` 指向同一配置的 libgemmul8.a。无参数运行可核对病态满秩矩阵、原始度量残差、三角方向、截断、非有限输入和低预算。

```bash
nvcc -O3 -I. $nvflags tools/gpu/research/check_cholesky.cu "$gem" -lcusolver -lcublasLt -lcublas -o "$work/check_cholesky"
flock "$lock" "$work/check_cholesky"
```

### 非收缩 MR-CISD 与 Q

[主入口与输入](mrci/FLOW.md#csf-输入和复现)使用单重态 CSF。已有 NPZ 可以跳过参考制备。以下命令在仓库根目录用 Bash 执行。设置 `work` 为新的输出目录，`lock` 为本机单卡锁，`b` 为已构建的同版 CUDA BAGEL 构建目录，`CUDA_HOME` 指向 CUDA 工具链。使用与构建相同的 MPI 编译器。在同一进程共享压缩图选择时需要 `-Wl,--export-dynamic`。

```bash
mod=tools.gpu.research.mrci
src=tools/gpu/research/mrci
driver="$work/reference"
for key in CXXFLAGS CPPFLAGS LDFLAGS LIBS; do
  read -r -a "$key" <<<"$(sed -n "s/^$key = //p" "$b/src/Makefile")"
done
mpicxx "${CXXFLAGS[@]}" "${CPPFLAGS[@]}" -DBAGEL_CUDA -DHAVE_CONFIG_H \
  -I"$b" -I"$PWD" -I"$CUDA_HOME/include" "$src/reference.cc" -o "$driver" \
  -Wl,--export-dynamic -L"$b/src/.libs" -Wl,-rpath,"$b/src/.libs" -lbagel "${LDFLAGS[@]}" "${LIBS[@]}"
```

检查容量规划时另编译并运行 [check_plan.cc](../../tools/gpu/research/casscf/checks/check_plan.cc)。用独立测试核对主入口展开的参数、CPU 与 GPU 上的混合精度和 FP64 输出，以及冻结核和辅助指标顺序。

```bash
tests=("$mod".test_{csf,stream,host,offload,gemm,leg,implicit,refine,main})
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 python3 -B -m unittest "${tests[@]}"
```

[单重态 CSF 核验](../../tools/gpu/research/mrci/test_csf.py)在全 GUGA 图上完成两次生成元作用后才投影到变分空间。比较完整谱、CAS 投影的一至三阶矩和精确对角元。另测非半满空间、分解收缩、重启、简并组旋转和 [Dyall 恒等式](nevpt2/FLOW.md#变分能与二阶对角项的差异)。记录 `csfs`、`space`、`restarts`、`residual`、`overlap` 与 `cas_weight`。CPU 和 GPU 单次作用的计时须使用同一向量并分别预热。整次耗时另列建图、迭代、真残差复验和可选分解。

[主机保存向量的求解器](mrci/FLOW.md#主机保存-davidson-向量的单卡求解)另核对随机稠密输入、交换符号间的交叉作用、CSR、重启后的投影秩及紧凑传输。与全驻留结果比较能量、全 CAS 权重和直接残差。用同一组输入和迭代选项对照 `--wide-transfer`，分别列出 `sigma_vectors`、`transfer_seconds`、`transfer_bytes` 和 `transfer_saved_bytes`。若 GPU 的对角元已在主机生成，后两项之和应为 `16 * csfs * sigma_vectors`。速度测试须单列新旧主机归约、锁页缓冲回退和 FP64 复验时间。运行中可从进程状态读取常驻内存、换页量和 I/O 计数，测量保存在 `.local/`。

可选的 [MR-CISD 乘积适配器](../../tools/gpu/research/mrci/csf_gemm.py)需要启用双精度的 GEMMul8 构建，设置 `GEMMUL8_ROOT` 指向其安装目录，编译到包目录外。主机内存压缩和空穴分解可独立测试。先用随机稠密积分对照直接 CSF 作用，分别核对两种电子数、空穴和粒子投影、单个超宽输出的分段、重启后重新压缩的投影、粗搜暂停和物理算符回退。核对一次变分计算时保持参考归档、求根数、目标选择、容差和最大空间相同。若修改态平均根数，单列结果并按态重叠配对。

```bash
nvcc -std=c++20 -arch=native -O3 -shared -Xcompiler -fPIC -DBAGEL_GEMMUL8 \
  -I. -I"$GEMMUL8_ROOT/include" tools/gpu/research/mrci/csf_gemm.cu \
  "$GEMMUL8_ROOT/lib/libgemmul8.a" -lcublas -lcublasLt -o "$work/libcsfgemm.so"
BAGEL_CSF_GEMM_LIBRARY="$work/libcsfgemm.so" BAGEL_TEST_CUDA=1 \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 flock "$lock" python3 -B -m unittest \
  "${tests[@]}"
```

核对 `refresh_gemm` 的 `ozaki_probes`、`ozaki_calls`、`fp64_calls`、`ozaki_rejected` 和 `ozaki_error`。一项乘积的首次试算无法保证所有后续输入精确。检查实际刷新阶段、`final_history`、`final_space` 和逐根物理验收所用的后端。用进程采样补充库内缓存和内存规划，报告测量间隔，区分显存峰值、结束时保留量与分配器限额。

用 `--warp-panels` 核对成对轨道的分段、半三角回写和稀疏自旋变换。用 `--preconditioner cas` 在相同参考和容差下核对全 CAS 投影和 +Q。额外试用 `schur` 或 `feedback` 时把预条件器内的传输量加到总计。采用 `--tune-gemm --cache-mib 128` 时，测试同址改写、切换地址、非连续面板、尾块形状和内存不足。检查 `cache_checks`、`cache_changes` 和 `ozaki_reuse`。不能按地址推断设备输入未变。可选 `--check-ozaki20` 使用独立的 20 模直接复验。记录高精度直接验收的耗时、能量及残差。若另做原生 FP64 核对，须将额外耗时和差值单列。

启用 `--tune-gemm --quick-tune` 时，按模数分别列出首列、第二列与后续列的时间。检查两个实例独立核对首个同形状面板、原地改写后重新编码、尾块尺寸变化和数值回退。对比普通调优的计时次数与速度回退次数，两种模式的探测形状数可以不同。

启用 `--resident-coarse` 时记录最大实际宽度、主机进程峰值与历史预留量。检查 `coarse_inner` 的位移、拒绝原因和刷新后的残差。区分 `coarse_correction` 与普通 `coarse_threshold`。在任一根失败时核对保留方向、试探行重建和最终根归属。另用小图核对稀疏生成元组合的两个方向及活性块，比较 OpenMP 与 NumPy 的扇区投影、整组旋转和物理残差。

对于 `--resident-refine`，区分外层轮数、`inner.inner_iterations` 和 `approximate_vectors`。用 `inner.rejected` 检查是否恢复普通 Davidson，并用 `inner.physical_accepted` 检查接受的线性修正是否通过了完整物理验收。核对负曲率、显存不足、部分根失败和简并组旋转。用相同向量核对 `--fast-fp32` 的逐列误差和预热后耗时。对照 `host-schur` 与 `schur` 的边界投影、显存和主机开销。总通信量须包括 `preconditioner_stats.schur_transfer_bytes`。内层的作用和搬运已分别计入 `all_action_seconds` 和 `transfer_seconds`，主机正交化计时包含预条件更新，拆分后再相加。

把功率、时钟、显存及 GPU 活动采样与作用起止时间对齐，区分稳定乘积、预热、搬运、CPU 归约及空档。分开报告线程块资源限制给出的理论占用率和硬件计数器测到的实际占用率。功率与设备忙碌比例都不能代替线程束计数。

独立 RHF 比较工具 [benchmark.py](../../tools/gpu/benchmark.py) 的 `--cpu-metric chol_svd` 仅指定 CPU 对照的度量算法，缺省保留原输入。与旧 CPU 对照的偏差须单列。设备传输检查在计算迭代开销时另计每次有日志的乘法校准读取的三组 128 个双精度数。核对校准计数，并保留实际搬运总量。非收缩 CI 研究输入及验收见[方法说明](mrci/FLOW.md#非收缩-mr-cisd)。

### SA-DSRG-MRPT2c 的能量与响应

沿用上面的参考驱动、单卡锁和可选乘法库。按[直接压缩入口](dsrg/FLOW.md#直接从压缩-csf-计算)运行常规输入的参考部分，冻结数取自清单。工作目录应有可用的临时内存盘，退出时只保留输入、日志与小结果。用[同版单重态测试](../../tools/gpu/research/casscf/checks/check_table_free_singlet.cc)核对非半满维数，另用真实参考比较 CAS 能量和最终根。比较各实现时固定参考，记录根基底中的有效矩阵差异与激发能差异，区分完整变换、矩形变换、原生 FP64 与可选乘积库。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m unittest discover -s tools/gpu/research/dsrg -t . -v
BAGEL_TEST_CUDA=1 flock "$lock" python3 -B -m unittest discover -s tools/gpu/research/dsrg -t . -v
python3 -B -m unittest tools.gpu.research.common.test_df tools.gpu.research.common.test_panels tools.gpu.research.nevpt2.invariant.csf.test_integrals tools.gpu.research.mrci.test_reference
```

[分子响应](dsrg/RESPONSE.md)需要 PySCF。从标准输入调用 `driver --cartesian` 时，用支持 `prepare-orbitals` 的同版参考驱动，测试非半满模型前确认 CASSCF 和 CUDA CI 聚合单元同时重编。强制设备积分需要 CuPy 与提供 `int3c2e_bdiv` 导数接口的 GPU4PySCF。按 `reference_seconds`、`input_and_adapter_seconds` 和 `samples` 分开报告，注明首次调用开销。指定目标用 `--gradient I` 或 `--pair I J`，只比较模型耦合时加 `--model-only`。同一参考下核对选择结果和全态矩阵，注明 `factorization`、右端数及 `worst_cp_residual`。报告是否设置了预编译图 `BAGEL_GUGA_LIBRARY`。分别核对设备常驻、辅助壳重算和主机分块。分别检查原始参考驻定性、轨道与 CI 耦合方程残差、移动基组、辅助度量和冻结分界。用多步长能量及跨几何 CSF 重叠核对非简并点，用局部平滑基底中的有效矩阵检查交叉点。记录相位处理、绝对误差、未测项及实际跳过的测试。

## 数值比较

**所有基准沿用负责人指定的计算参数。** 未给出的值沿用程序缺省。不得为达标、提速或减少迭代擅自修改收敛阈值、积分筛选、态平均、活性空间、初猜、冻结核、位移或其他计算条件。输入阈值和实际有效阈值分开记录。参数变更及科学合理性由负责人决定。

CPU FP64、GPU FP64、补偿计算和 Ozaki II 都是有限精度实现。线程、BLAS 归约顺序、FMA、相消、度量条件数与截断会影响白化及后续非线性迭代。近简并时还须核实态和轨道子空间的对应关系。没有独立误差估计时，与某个 FP64 结果更接近只能说明一致性。

令差异为 $D$，严格目标为 $T$。下表适用于所有体系及方法。能量以 Eh 计，梯度及耦合分别以 Eh/bohr 和 bohr⁻¹ 计。

| 对象 | $D$ 的定义 | $T$ | 主动排查 |
| --- | --- | --- | --- |
| RHF、ROHF、UHF、CASSCF 及每个最终态 | 两个实现逐项绝对差 | $10^{-9}$ | $10^{-6}$ |
| 所有两两能隙 | 两端分别由未舍入态能量构造，再取差的绝对值 | $10^{-9}$ | $10^{-6}$ |
| 梯度、导数耦合 | 每个原子的三维差向量欧氏范数 | $10^{-8}s$ | $10^{-5}s$ |
| 算子、矩阵、张量 | 完整数学对象的差的 Frobenius 范数 | $10^{-11}s$ | $10^{-8}s$ |

向量和张量取 $s=\max(1,\lVert a\rVert,\lVert b\rVert)$，范数与该行相同。梯度直接比较。耦合对整个态对只允许一次共同相位翻转，两个方向也共用符号。对称压缩的非对角项按其数学重数累计平方和，全部分块处理完再开方。总能量不用相对缩放，平均能量只能补充逐态结果。每个 $i<j$ 都要计算

$$ D_{ij}=\left|(E_i^A-E_j^A)-(E_i^B-E_j^B)\right|. $$

[统一比较器](../../tools/gpu/bench/accuracy.py)报告 $R=D/T$。$R\le1$ 达到严格目标，$1<R<1000$ 照实标记超限并继续测试，$R\ge1000$ 主动调查实现、条件数和物理解。普通超限不终止后续任务，不丢弃计时，不调参重试，也不自动否定结果。

## 固定输入与收敛证据

固定输入算子只在有物理意义的边界取一次对照。首次构建后检查重叠、核哈密顿量、两中心和三中心积分。比较不同白化表示时固定原始度量、三中心积分和保留秩，复核白化缺陷及白化积分的 Gram 矩阵。首个相同密度用于 J/K/Fock，相同轨道用于活性积分，相同 CI 向量用于 Hamiltonian 作用和 RDM，相同试探方向用于轨道 Hessian。微扰在初次构建后检查源项和分母，在导出前检查有效哈密顿量及响应算子。显式诊断与整程计时分开。常规测量无需逐步双算、同步下载或对齐中间轨迹。

保留自洽、Davidson 真残差、信赖域、轨道梯度、T、λ 和 Z 各自的停止条件，以及分母、度量秩、非有限值和溢出保护。崩溃、漏根、非法输出、NaN、Inf、未收敛和缺少证据单列。检查结果时分读 `execution`、`convergence`、`coverage`、`accuracy`、`timing` 和 `accepted`。没有对照时不得推断精度。新报告不会自动收录。

以独立进程墙钟计时，排除排队和等锁时间。仅对相同输入、起点、任务范围与可比条件计算 CPU/GPU 墙钟比。各批报告重复次数、中位数、实际后端、迭代和拒步数。独占与共用阶段分列，并行累计时间不能加作墙钟。单次测量、计时分辨率下限和缺测须标出。重启、固定轨道或同卡版本对照单列。

## 回归与归档

MS-MR 计时须区分 [联合分母判秩](caspt2/FLOW.md#截断附近的秩判定)、[设备常驻求解](caspt2/AMPLITUDES.md#ms-mr-的单卡路径)和设备原方程核验。按根记录 GPU 步数、完整步数、原方程最终残差、求精次数与主机回退。独立验证使用同一振幅对照主机生成队列，无需在正式测量中重复。设备边界向量字节数不包含因子、正反变换或标量。

[SS-SR 和 MS-MR 成对重启](../../examples/active_guess/README.md#用同一份参考比较两种内收缩)的输入生成与报告检查可以在 CPU 上测试。运行 `python3 -B -m unittest tools.gpu.bench.tests.test_xms_paired`。在仓库根目录用 `python3 -B -m unittest discover -s tools/gpu/research/caspt2` 检查原有的固定参考工具。配置 `BAGEL_XMS_ARCHIVE` 指向历史 `results` 目录时还会核对历史报告，未提供时这部分单列为跳过。两类脚本均不启动分子计算。

在仓库根目录运行 `python3 -m unittest discover -s tools/gpu/bench/tests` 和 `python3 -B tools/gpu/test_gpu.py`。主机配置测试见 [check_options.cc](../../tools/gpu/check_options.cc) 和 [check_backend_options.cc](../../tools/gpu/check_backend_options.cc)，用同一构建的头文件和库链接并启用断言。设备核验见 [DF 交接与分块](../../tools/gpu/research/casscf/checks/check_lease.cu)、[K2ext](../../tools/gpu/research/caspt2/check_ozaki.cc) 和 [Z 作用](../../tools/gpu/check_response.cc)。

[直接半变换回归](../../tools/gpu/research/casscf/checks/check_mma.cu)需具备 GEMMul8 3.5.7 源码头文件。在支持 INT8 MMA 的设备上运行以下命令，核对 14、18 模各自的 `outputs_with_guards` 和 `skipped`。覆盖 32、64、96 列布局、零行、末块、试探向量复用和容量不足时的回退。跳过的布局单独记录。任一模数没有可用布局时，程序返回 77。

```bash
nvcc -O3 -std=c++20 -arch=native -I. -I"$GEMMUL8_ROOT/include" \
  tools/gpu/research/casscf/checks/check_mma.cu -L"$GEMMUL8_ROOT/lib" \
  -lgemmul8 -lcublas -lcublasLt -o "$BUILD_DIR/check_mma"
"$BUILD_DIR/check_mma"
```

沿用上述编译选项，分别替换源文件和输出名，核对[三种模数的首次编码和缓存复用](../../tools/gpu/research/casscf/checks/check_encode.cu)、[流式归约](../../tools/gpu/research/casscf/checks/check_streamed.cu)和[白化工作区不足时的补偿求和](../../tools/gpu/research/check_whitening_fallback.cu)。编码检查覆盖 14、18、20 模，另对照 18 模的直接三角索引和映射索引。

### 检查批量整数乘法和 Gram

[独立程序](../../tools/gpu/research/rhf_gram.cu)使用与 BAGEL 作业相同的 GEMMul8、cuBLAS、cuBLASLt 和设备。运行前确认动态库搜索路径，记录输出的 `cublas_version`。编译器版本不能说明进程实际加载了哪个库。

```bash
nvcc -O3 -std=c++20 -arch=native -I. -I"$GEMMUL8_ROOT/include" \
  tools/gpu/research/rhf_gram.cu -L"$GEMMUL8_ROOT/lib" \
  -lgemmul8 -lcublas -lcublasLt -o "$BUILD_DIR/rhf_gram"
flock "$BAGEL_WORK/.gpu0.lock" "$BUILD_DIR/rhf_gram"
```

第一项直接调用 `cublasGemmStridedBatchedEx`，每个有效输出都应为 $127^2 (26240-19)=422918509$。第二项检查短对角块的下三角，全一输入的每个点积都应为 26222。两项均要求 `mismatches=0`。程序在任一精确检查失败时返回非零，通过后继续核对小面板的 GEMM 与 SYRK。核验不依赖分子输入或 CI 表。

### 其他固定输入检查

[固定输入的 CASSCF 面板](../../tools/gpu/research/casscf/checks/check_schedule.cc)和 [Rys 积分导数](../../tools/gpu/check_grad_rys.cc)用同一配置编译并链接 `libbagel`。面板检查对照原生 FP64，覆盖 `fast` 和 `accurate` 的准备、迭代、缓存复用及 `fast` 的末期校正。Z 检查用 CUDA 头文件及 `-DBAGEL_CUDA` 编译，链接响应设备对象及其 BLAS、CUDA 和可选 GEMMul8 依赖。核对 `CAS_RESPONSE_Z_PAIRS` 与 `CAS_RESPONSE_STAGE` 中的采用次数、首次核验和回退。Rys 以普通零指数壳的四中心结果为参照。

[响应核验](../../tools/gpu/check_response.cc)还覆盖有序 CSF 激发、两个诱导 Hamiltonian、单双右端切换、非对称 Y 密度、缺块、转置、FP64 和工作区不足。用同一构建的配置头和 CUDA 头编译，定义 `BAGEL_CUDA`，链接 `libbagel` 与 `libcudart`。[三中心导数核验](../../tools/gpu/check_df_gradient.cc)将主基至 f、辅助基至 g 的 50 种组合及[主基至 g、辅助基至 i](rhf/DF.md#角动量范围与核验)的全部 105 种组合与不筛选的主机 Rys 比较。每组检查单目标、双目标和两个预算。使用生产构建相同的 BLAS、OpenMP 运行库和 Boost 序列化库。单壳内的 BLAS 使用一个线程。两项均在锁定的单卡上独立运行。

复核 CI 选路时，使用启用 cuSOLVER 的共享库构建、同一套 MPI 和主机编译器。以下命令用于独立的算子诊断，需预先将 `CUDA_VISIBLE_DEVICES` 设为空闲单卡的物理编号，并将构建依赖加入头文件、链接及动态库搜索路径。使用可同时容纳两种布局的设备和已有的 `cas12-12.bgcsf`。诊断调整传给工厂的预算，不改变基准输入。

```bash
g=tools/gpu/research/casscf/guga
lock="$BAGEL_WORK/.gpu${CUDA_VISIBLE_DEVICES:?}.lock"
out=$(mktemp -d "$BAGEL_WORK/ci-check.XXXXXXXX")
nvcc -O3 -arch=native -std=c++17 -Xcompiler=-fopenmp -I. -I"$g" \
  "$g/wide/check.cu" -o "$out/check" -lcublas
mpicxx -O2 -std=c++17 -fopenmp -I. -I"$BUILD_DIR" -I"$CUDA_HOME/include" \
  "$g/wide/check_dispatch.cc" -L"$BUILD_DIR/src/.libs" -lbagel -L"$CUDA_HOME/lib64" -lcudart -o "$out/dispatch"
export LD_LIBRARY_PATH="$BUILD_DIR/src/.libs:${LD_LIBRARY_PATH:-}"
flock "$lock" "$out/check" "$tables/cas12-12.bgcsf"
flock "$lock" "$out/dispatch" "$tables/cas12-12.bgcsf"
```

双态 MRCI 的[回归程序](../../tools/gpu/check_mrci.py)使用已有 LiH 参考输入。运行 `python3 -B -m tools.gpu.check_mrci "$BAGEL_CPU_BINARY"` 对照默认路径与完整四阶跃迁密度。单卡测试改用 CUDA 程序并加 `--cuda`，只加速参考态。

保留输入、版本和未提交变更、构建、线程及绑核、设备、内存限制、日志、残差、计时、物理量和回退原因。独立 CASSCF 基准确认后整批替换，不追加旧结果或另建历史表。运行与候选资料分存于 `.local/benchmarks/`，实验、剖析、文献、论文和任务分别归档。先检查构建、生成器、回退和历史复现依赖，再逐字节核对迁移副本。实验和论文复现不计算文件哈希。同步排除 `.local/`、个人配置、编辑器文件及构建缓存，不覆盖其他作业。发布副本使用干净源码，不携带本地归档和旧 Git 历史。
