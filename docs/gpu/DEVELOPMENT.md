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

仅测 RHF 与 CASSCF 可设置 `ENABLE_SMITH=0`。每种配置使用独立的构建和安装目录。CUDA 基础版需要支持 C++17 的 nvcc、cudart 和 cuBLAS，在配置前设置 CUDA 的 PATH、库路径和链接选项。配置会独立探测 cuSOLVER，检查 `src/Makefile` 的 `NVCCFLAGS`。若要使用 Ozaki II，构建 [GEMMul8](https://github.com/RIKEN-RCCS/GEMMul8) 的 INT8、双精度输入输出版本并导出 `GEMMUL8_ROOT`，另需 cuBLASLt 和支持 C++20 的 CUDA 编译器。异构设备交叉编译时显式选择目标架构。

```bash
NVCC_CCBIN=g++-12 make -C "$GEMMUL8_ROOT" -j8 BACKEND=cuda GPU_ARCH=auto \
  OPS="gemm syrk trmm" OZ2_BACKENDS=INT8 CORE_TYPES=double \
  CORE_UNDO_TRIPLES=double_double_double GEMM_TYPE_TRIPLES_REAL=d_d_d \
  GEMM_TYPE_TRIPLES_COMPLEX= SYRK_TYPE_PAIRS_REAL=d_d SYRK_TYPE_PAIRS_COMPLEX= \
  TRMM_TYPE_TRIPLES_REAL=d_d_d TRMM_TYPE_TRIPLES_COMPLEX= lib/libgemmul8.a
```

保持上游生成代码、`configure.ac`、`Makefile.am` 与分发文件一致。修改规则后再运行 `autoconf`、`autoheader` 和对应的 `automake`。使用 `make dist` 生成源码包。解包后再次配置，核对头文件、生成队列、辅助基和输入集。分别测试 CPU、原生 CUDA、cuSOLVER 和 GEMMul8，覆盖 SMITH 开关、增量和空目录构建，查看设备是否实际参与运算。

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

常规八例共用一份[清单](../../examples/gpu/suite.json)。两项高成本任务仅在负责人明确点名时单独启动。两项都只测 GPU CASSCF 能量。`dz14` 使用同一个启用 cuSOLVER 的 `BAGEL_GPU_BINARY`，复用 `cas14-14.bgcsf`。例如已明确指定该例时，运行 `python3 -m tools.gpu.bench run --cases dz14 --method casscf --tasks energy --backend gpu --threads 4 --repeat 3 --tables "$tables"`。按 [CI 选路记录](casscf/CI.md#显存预算与逐态工作区)核对实际后端。`--wide-probe` 仅供复现先前的独立诊断。`dpp16` 仍使用 GUGA 的 `--cuda-build`。

方法可选 `rhf`、`casscf`、`xms-caspt2`、`sc-nevpt2`、`mrci`。CASSCF 和 XMS-CASPT2 可分别请求 `gradient`、`nac` 或联合求解。`--no-reuse-df` 可用于单独核对相邻阶段的积分交接。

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

- RHF 核对 `CUDA_SPECTRAL` 的秩和初末缺陷、`CUDA_SCF_PHASE` 的顺序及 `CUDA_SCF_PRECISION` 的末期复核次数。CASSCF 核对 `CUDA_CAS_PHASE`、`CUDA_CAS_USAGE` 各阶段的模数和实际调用数。
- 对照 `CASPT2_GPU_REQUEST` 与 `CASPT2_GPU_ITERATION`，分别查看 T 和 λ 的初期与校正阶段调用次数。K2ext、Z 和 NEVPT2 核对 `CASPT2_GPU_K2EXT_PLAN`、`CAS_RESPONSE_Z_PAIRS` 和 `NEVPT2_GEMM`。某阶段可完全回退至 FP64。
- 比较耗时前核对 RHF、AVAS、CASSCF 宏步、微步、拒步、CI 工作量、各态残差及各右端迭代数。[CASOPT_PROF](../../src/casopt/profile.h) 的 `complete` 包含半正则化，排除 RHF、AVAS 和进程启动。`macro_sum` 只计宏迭代，`micro` 包含 `hvp`。遇到不同收敛解时先核对活性子空间和态的对应关系。

## 数值比较

**所有基准沿用负责人指定的计算参数。** 未给出的值沿用程序缺省。不得为达标、提速或减少迭代擅自修改收敛阈值、积分筛选、态平均、活性空间、初猜、冻结核、位移或其他计算条件。输入阈值和实际有效阈值分开记录。参数变更及科学合理性由负责人决定。

CPU FP64、GPU FP64、补偿计算和 Ozaki II 都是有限精度实现。线程、BLAS 归约顺序、FMA、相消、度量条件数与截断会影响白化及后续非线性迭代。近简并时还须核实态和轨道子空间的对应关系。没有独立误差估计时，与某个 FP64 结果更接近只能说明一致性。

令差异为 $D$，严格目标为 $T$。下表适用于所有体系及方法。能量以 Eh 计，梯度及耦合分别以 Eh/bohr 和 bohr⁻¹ 计。

| 对象 | $D$ 的定义 | $T$ | 主动排查 |
| --- | --- | --- | --- |
| RHF、CASSCF 及每个最终态 | 两个实现逐项绝对差 | $10^{-9}$ | $10^{-6}$ |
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

在仓库根目录运行 `python3 -m unittest discover -s tools/gpu/bench/tests` 和 `python3 -B tools/gpu/test_gpu.py`。主机配置测试见 [check_options.cc](../../tools/gpu/check_options.cc) 和 [check_backend_options.cc](../../tools/gpu/check_backend_options.cc)，用同一构建的头文件和库链接并启用断言。设备核验见 [DF 交接与分块](../../tools/gpu/research/casscf/checks/check_lease.cu)、[K2ext](../../tools/gpu/research/caspt2/check_ozaki.cc) 和 [Z 作用](../../tools/gpu/check_response.cc)。

[直接半变换回归](../../tools/gpu/research/casscf/checks/check_mma.cu)需具备 GEMMul8 3.5.7 源码头文件。在支持 INT8 MMA 的设备上运行以下命令，核对 14、18 模各自的 `outputs_with_guards` 和 `skipped`。覆盖 32、64、96 列布局、零行、末块、试探向量复用和容量不足时的回退。跳过的布局单独记录。

```bash
nvcc -O3 -std=c++20 -arch=native -I. -I"$GEMMUL8_ROOT/include" \
  tools/gpu/research/casscf/checks/check_mma.cu -L"$GEMMUL8_ROOT/lib" \
  -lgemmul8 -lcublas -lcublasLt -o "$BUILD_DIR/check_mma"
"$BUILD_DIR/check_mma"
```

[固定输入的 CASSCF 面板](../../tools/gpu/research/casscf/checks/check_schedule.cc)和 [Rys 积分导数](../../tools/gpu/check_grad_rys.cc)用同一配置编译并链接 `libbagel`。面板检查对照原生 FP64，覆盖 `fast` 和 `accurate` 的准备、迭代、缓存复用及 `fast` 的末期校正。Z 检查用 CUDA 头文件及 `-DBAGEL_CUDA` 编译，链接响应设备对象及其 BLAS、CUDA 和可选 GEMMul8 依赖。核对 `CAS_RESPONSE_Z_PAIRS` 与 `CAS_RESPONSE_STAGE` 中的采用次数、首次核验和回退。Rys 以普通零指数壳的四中心结果为参照。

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

保留输入、版本和未提交变更、构建、线程及绑核、设备、内存限制、日志、残差、计时、物理量和回退原因。运行、候选、确认及历史资料分存于 `.local/benchmarks/`，实验、剖析、文献、论文和任务分别归档。先检查构建、生成器、回退和历史复现依赖，再逐字节核对迁移副本。实验和论文复现不计算文件哈希。同步排除 `.local/`、个人配置、编辑器文件及构建缓存，不覆盖其他作业。发布副本使用干净源码，不携带本地归档和旧 Git 历史。
