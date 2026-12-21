# 2026-12-20 单卡 CASSCF 工程验证

本次检查覆盖[程序接口、调度和数据交接](../../../../../docs/gpu/casscf/INTERNALS.md)。原有 [TPE 研究](../research.md)的能量和耗时仍来自存档。这里的测试单列，避免用一次功能检查更新性能基准。

## 构建与测试范围

- 在独立构建目录使用 GCC 12.4、CUDA 12.9、GEMMul8 3.5.7、Intel MPI、MKL 和 OpenMP。`--enable-cuda --disable-smith` 完成全程序构建和增量构建，`--disable-cuda --disable-smith` 单独编译链接了 `libbagel_casscf.a`。没有测试 SMITH 或核梯度。
- 从同一 CUDA 构建用 [build.sh](../../build.sh) 生成 `probe`。生产版 `cuda_ci.o` 内原来 8 个 CI 内核比较环境变量的名称均已移除。诊断版本单独编译 [ci_diagnostics.h](ci_diagnostics.h)，保留 8 个开关。[选项测试](check_options.cc)在同一组覆盖值下分别运行两种配置。
- 本地和集群均以含 NumPy 的 Python 运行 `python3 -B tools/gpu/test_gpu.py`，38 项通过。另做了 3 项波函数比较测试、两态和三态 CI 响应与曲率核对。用 [check_plan.cc](check_plan.cc) 检验内存边界和保护机制。额外的重构前后对照覆盖 148,608 组尺寸与内存预算，面板大小、内存复用和回退结果一致。
- 用[输入生成程序](../../../inputs.py)重建 TPE 的 SA2、SA3 与 CAS(8,8)、CAS(10,10) 四种组合。将存档中的 `csf_table` 改成相对路径后，四份 JSON 的字段分别与对应原作业一致。按[生成说明](../../../../../docs/gpu/REFERENCE.md#tpe-state-averaging-inputs)生成的两份 CSF 表与原表逐字节相同。

## 隐式 CSF 对角元检查

[check_diagonal.cu](check_diagonal.cu) 单独调用[隐式对角元内核](../../../../../src/multi/casscf/cuda/ci/sigma.cuh)。在可见 CUDA 设备的机器上，从仓库根目录执行以下命令。`CXX` 可指定当前 CUDA 工具链支持的主机编译器，未设置时使用系统的 `c++`。测试需要 cuBLAS，无需链接 BAGEL。

```bash
repo=$PWD
work=$(mktemp -d)
nvcc -std=c++20 -ccbin="${CXX:-c++}" -arch=native -O3 -I"$repo" \
  tools/gpu/research/casscf/checks/check_diagonal.cu -o "$work/check_diagonal" -lcublas
"$work/check_diagonal"
```

测试用 131 行覆盖空行、末尾不足一个线程块的行、重复自连接，以及不相邻的多个连接指向同一个非自身目标的情况。部分行有 20 个自连接，超过可缓存的 16 个索引，用于检查回退到完整扫描后是否仍计入全部交叉项。三次计算共用同一张稀疏连接表。第一次将双电子积分全部置零，随后两次改变积分，检查首次分类能否保留后续计算需要的交叉项。

每次计算都要通过两项检查。

- **逐行标志。** 仅有重复非自身目标的行保留完整搜索标志。重复自连接始终计入交叉项，单独出现时不触发完整搜索。
- **完整对角向量。** CPU 对每行中指向相同目标的所有有序连接对求和。记 CPU 和 GPU 的对角向量为 $d_c$ 和 $d_g$，要求误差和容差均有限，且 $\lVert d_g-d_c\rVert_2\leq\max(10^{-12}\max(\lVert d_c\rVert_2,\lVert d_g\rVert_2),10^{-12})$。

程序逐次输出 `norm_error`。通过时退出码为零，末行包含 `checked=3 failed=0`。`abs_fallback` 统计仅靠绝对容差通过的次数。此处按固定算子规则验收。

## 隐式 CI 的占据数收缩

[check_occupation.cu](check_occupation.cu) 逐根比较完整的 $Hc$。CPU 直接按全部轨道对计算，GPU 利用对角生成元 $S_d$ 的对角元 $n_{id}$，把 $B_{id}=n_{id}c_i$ 代入收缩。每次积分更新预先计算 $F_{ia}=\sum_d n_{id}V_{da}/2$ 和 $G_{ia}=h_a+\sum_d n_{id}V_{ad}/2$，反复作用时只有非对角轨道对参与矩阵乘法。两份缓存共占 $16\,N_{\mathrm{CSF}}N_{\mathrm{pair}}$ 字节。

从仓库根目录编译，运行时只暴露一张空闲 GPU。

```bash
work=$(mktemp -d)
nvcc -std=c++20 -ccbin="${CXX:-c++}" -arch=native -O3 -I. \
  tools/gpu/research/casscf/checks/check_occupation.cu -o "$work/check_occupation" -lcublas
"$work/check_occupation"
```

测试覆盖 10 和 12 个轨道、1 至 8 根、两次积分更新，故意使用非对称测试矩阵来区分两种交叉项。另检查非对角链接混入对角生成元及预算少 1 字节时的回退。单卡首次测试的 144 个向量中，最大绝对范数差为 1.656×10⁻¹³，`failed=0`、`abs_fallback=0`。

在[基准](../stable/README.md)中检查 `CUDA_CI_OCCUPATION`。生产程序仅在隐式增量 Davidson 的首组真实向量上试测，按正反顺序各测一次。每根都须通过完整向量范数检查，且较慢的一次新路径须比原路径较快的一次至少省时 5%，收益还需超过实测的单次启动开销。独立残差复核与广义求解回退始终使用原始完整收缩。

## Oxazole 端到端检查

使用[诊断输入](../diagnostic_inputs.json)的 `ox.input`。SA8-CAS(12,10)，aug-cc-pVDZ / aug-cc-pVDZ-JKFIT，142 个 AO，526 个辅助函数，13,860 个单重态 CSF。沿用同一份初猜和收敛条件。显式选择 `reference_metric=false`、`metric_inverse=spectral`、`ozaki2_metric_moduli=20`、`reuse_cas_df=true`、`adaptive_precision=true`、`cumulative_recovery=true`。两次均由原子初猜完成 RHF 和 CASSCF。单张 RTX 3090，主机为 Xeon Silver 4310，使用 4 个物理核。生产程序自动选路，诊断程序设 `BAGEL_CAS_H=csr`。

| 核对对象 | 结果 |
|---|---|
| RHF | 两次均为 16 步，−244.64618110845399 Eh，残差 7.5221×10⁻⁹ |
| DF 交接 | 已白化张量 42,723,824 字节，度量为单位阵，`host_copy=0` |
| 活性空间积分 | 各检查 10,000 项，范数误差 2.06932×10⁻¹⁶，`failed=0`、`abs_fallback=0` |
| CASSCF | 两次均为 16 个宏步、140 个微步，8 个终态能量和 28 个能隙的日志差值均为零 |
| 自适应决策 | 预计 CI 占主导，关闭 DF 的 FP32 试算。Davidson 和 Schur 分别做 16、32 次复核，Schur 无重试或截断 |

这两份程序复用了同一套核心实现。结果检验了构建和诊断开关的隔离，独立的 CPU 数值参照见[相关实验](../research.md#固定-d-初态跨后端随后放开输入)。

## 复核原始文件

原始构建、输入和日志保存在集群 `engineering-1220-u08gtI` 下。下面的命令读取原始结果，逐态计算能量差与两两能隙差。

```bash
root=$BAGEL_WORK
cas="$root/source/tools/gpu/research/casscf"
cd "$root/engineering-1220-u08gtI"
PYTHONPATH="$cas" python3 -B - <<'PY'
from pathlib import Path
import re
from full_summary import checks, profile_fields
logs = [Path(d, "run.log").read_text() for d in ("smoke", "diag-case")]
states = []
for log in logs:
    assert "EXCEPTION RAISED" not in log
    assert "SCF iteration converged" in log and "Second-order optimization converged" in log
    assert "host_copy=0 prewhitened=1" in log
    assert re.search(r"CUDA_CAS_ERI checked=10000 .*abs_fallback=0 failed=0\b", log)
    timing = profile_fields(log)
    assert (timing["macros"], timing["micros"]) == ("16", "140")
    record, = re.findall(r"CUDA_CASSCF energies (.*)", log)
    states.append(list(map(float, record.split())))
    assert len(states[-1]) == 8
results = checks(*states)
print(results)
assert all(item["failed"] == 0 and item["abs_fallback"] == 0 for item in results.values())
PY
```

## 显存复用、旋转和预条件检查

[check_ci_stream.cu](check_ci_stream.cu) 直接编译 CI 实现以检查私有内核。无需另行链接 `cuda_ci.o`。测试覆盖非连续输入、末尾不足一组的列、单块和多块修正、原位覆盖、部分态收敛、异常值拒绝，以及两种自旋的带符号旋转。与 CPU 有序计算逐个比较完整矩阵和向量，共 28 项。

[check_dav.cu](check_dav.cu) 用 1,000,003 项向量对照 CPU 双精度除法和 GPU 上经校正的单精度倒数，另外检查 7 项极值或非有限输入。主机端的 [check_plan.cc](check_plan.cc) 也检查范围保护。

从仓库根目录运行以下命令。若使用构建目录的编译配置，保持相同的 CUDA 编译器、主机编译器和库搜索路径。

```bash
work=$(mktemp -d)
checks=tools/gpu/research/casscf/checks
for name in check_ci_stream check_dav; do
  nvcc -std=c++20 -ccbin="${CXX:-c++}" -arch=native -O3 -DBAGEL_CUSOLVER -I. \
    "$checks/$name.cu" -o "$work/$name" -lcusolver -lcublas
  "$work/$name"
done
```

DF 测试链接与生产程序一致的 `cuda_backend.o` 和 GEMMul8。运行 `check --ozaki` 可检查 CA 主机副本、AC 主机回退和两块都留在显存时的响应。`check_lease --ozaki` 覆盖原始输入与输出共用缓冲、延迟回读、谱度量及旋转后的数据保留。`check_schedule` 比较两次更新、每次两个独立试探向量的完整闭壳层和活性响应，包含窄列半变换。单卡实测分别通过，后两项分别为 65 和 92 次比较。所有检查的 `failed` 和 `abs_fallback` 均为零。
