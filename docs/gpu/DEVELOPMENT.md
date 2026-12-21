# 开发和交接

## 准备环境

以下命令从仓库根目录运行。需要支持 OpenMP 的 C++ 编译器、MPI、与其匹配的 Boost、MKL、Python 3.10 以上版本、NumPy 和 SciPy。CUDA 基础版需要 nvcc、cudart、cuBLAS。八例基准还需要 cuSOLVER、cuBLASLt 和按[说明](REFERENCE.md#optional-ozaki-ii-backend)构建的 GEMMul8。

设置 `BOOST_DIR`、`ONEAPI_SETVARS` 和 `MPI_IMPL` 以匹配本机。个人账户、登录和同步约定只写入仓库根目录的 `AGENTS.local.md`。其他开发者可以独立设置环境。

```bash
export BAGEL_WORK="${BAGEL_WORK:-$HOME/bagel-work}"
mkdir -p "$BAGEL_WORK"/{builds,benchmarks,experiments,archive,scratch}
export BUILD_DIR="$BAGEL_WORK/builds/cpu" PREFIX="$BAGEL_WORK/install-cpu"
ENABLE_CUDA=0 bash scripts/build_local.sh
export BUILD_DIR="$BAGEL_WORK/builds/cuda" PREFIX="$BAGEL_WORK/install-cuda"
ENABLE_CUDA=1 NVCCFLAGS="-arch=native" bash scripts/build_local.sh
```

若启用 Ozaki II，在第二次构建前导出 `GEMMUL8_ROOT`。交叉编译时替换 `-arch=native`。检查 `builds/cuda/src/Makefile` 的 `NVCCFLAGS` 是否包含所需宏。只在修改 Autotools 构建规则时重新生成构建文件。运行时使用对应安装目录的库，避免混用 CPU、GPU 版本。

## 从一个小任务开始

```bash
python3 -B tools/gpu/test_gpu.py
python3 -B tools/gpu/research/casscf/stable/test_stable.py
python3 -B tools/gpu/research/casscf/data/audit.py
python3 -B tools/gpu/research/precision/audit.py
python3 -B tools/gpu/research/precision/audit_rhf.py
```

以上检查无需 GPU。第一项还需主机 C++ 编译器。随后跑 [RHF 小算例](rhf/TESTING.md)和 [CASSCF 完整流程](casscf/TESTING.md)。更改公共调度或数值路径时按[验收规范](VALIDATION.md)扩大覆盖。

## 实验与存储

| 内容 | 存放位置 | 保留要求 |
|---|---|---|
| 正式基准 | 仓库 `stable/`，工作区 `benchmarks/` | 统一输入、完整运行条件、逐项结果和原始日志 |
| 探索性实现 | 仓库 `exploratory/`，工作区 `experiments/` | 问题、对照、改动、结论和复现程序 |
| 已结束研究 | `archive/` 和原研究目录 | 保留结论、适用范围及引用的数据 |
| 一次性产物 | `scratch/` | 结束后清理无引用的临时产物 |

共享机器约定 `source/` 为开发树，`dependencies/` 为依赖入口。历史实验路径相对于 `BAGEL_WORK`。旧报告沿用原始目录名。复现 SA3 或谱白化时，`BAGEL_CSF_TABLES` 可指定 CSF 表目录，默认使用 `$BAGEL_WORK/cas-all-1219/tables`。在新目录生成结果，避免覆盖归档。单卡作业共用同一把文件锁。

每轮实验记录日期、代码版本及未提交改动、编译选项、硬件与驱动、CPU 亲和性、输入、实际后端、重复次数和失败样本。共享数据用相对路径。文件名、大小和时间只能帮助定位变动，无法证明内容相同。需要完全相同时直接比较原件。缺少原件时写明不可复核。旧报告中的摘要只描述当时的检查。

结束前检查调用与引用，按[清理规则](IMPLEMENTATIONS.md)处置旧实现。更新 [STATUS](STATUS.md)、[DECISION](DECISION.md) 和 [ROADMAP](ROADMAP.md) 中受影响的条目。同步时排除个人配置、工作目录和编译缓存，先确认目标没有其他人的更新。
