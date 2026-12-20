# 2026-12-20 单卡 CASSCF 工程验证

本次检查覆盖[程序接口、调度和数据交接](../../../../../src/multi/casscf/cuda/README.md)。原有 [TPE 研究](../research.md)的能量和耗时仍来自存档。这里的测试单列，避免用一次功能检查更新性能基准。

## 构建与测试范围

- 在独立构建目录使用 GCC 12.4、CUDA 12.9、GEMMul8 3.5.7、Intel MPI、MKL 和 OpenMP。`--enable-cuda --disable-smith` 完成全程序构建和增量构建，`--disable-cuda --disable-smith` 单独编译链接了 `libbagel_casscf.a`。没有测试 SMITH 或核梯度。
- 从同一 CUDA 构建用 [build.sh](../../build.sh) 生成 `probe`。生产版 `cuda_ci.o` 内原来 8 个 CI 内核比较环境变量的名称均已移除。诊断版本单独编译 [ci_diagnostics.h](ci_diagnostics.h)，保留 8 个开关。[选项测试](check_options.cc)在同一组覆盖值下分别运行两种配置。
- 本地和集群均以含 NumPy 的 Python 运行 `python3 -B tools/gpu/test_gpu.py`，38 项通过。另做了 3 项波函数比较测试、两态和三态 CI 响应与曲率核对。用 [check_plan.cc](check_plan.cc) 检验内存边界和保护机制。额外的重构前后对照覆盖 148,608 组尺寸与内存预算，面板大小、内存复用和回退结果一致。
- 用[输入生成程序](../../../inputs.py)重建 TPE 的 SA2、SA3 与 CAS(8,8)、CAS(10,10) 四种组合。将存档中的 `csf_table` 改成相对路径后，四份 JSON 的字段分别与对应原作业一致。按[生成说明](../../../README.md#tpe-state-averaging-inputs)生成的两份 CSF 表与原表逐字节相同。

## Oxazole 端到端检查

使用[能量套件](../energy_suite.json)的 `ox.input`。SA8-CAS(12,10)，aug-cc-pVDZ / aug-cc-pVDZ-JKFIT，142 个 AO，526 个辅助函数，13,860 个单重态 CSF。沿用同一份初猜和收敛条件。显式选择 `reference_metric=false`、`metric_inverse=spectral`、`ozaki2_metric_moduli=20`、`reuse_cas_df=true`、`adaptive_precision=true`、`cumulative_recovery=true`。两次均由原子初猜完成 RHF 和 CASSCF。单张 RTX 3090，主机为 Xeon Silver 4310，使用 4 个物理核。生产程序自动选路，诊断程序设 `BAGEL_CAS_H=csr`。

| 核对对象 | 结果 |
|---|---|
| RHF | 两次均为 16 步，−244.64618110845399 Eh，残差 7.5221×10⁻⁹ |
| DF 交接 | 已白化张量 42,723,824 字节，度量为单位阵，`host_copy=0` |
| 活性空间积分 | 各检查 10,000 项，范数误差 2.06932×10⁻¹⁶，`failed=0`、`abs_fallback=0` |
| CASSCF | 两次均为 16 个宏步、140 个微步，8 个终态能量和 28 个能隙的日志差值均为零 |
| 自适应决策 | 预计 CI 占主导，关闭 DF 的 FP32 试算。Davidson 和 Schur 分别做 16、32 次复核，Schur 无重试或截断 |

这两份程序复用了同一套核心实现。结果检验了构建和诊断开关的隔离，独立的 CPU 数值参照见[相关实验](../research.md#固定-d-初态跨后端随后放开输入)。

## 复核原始文件

原始构建、输入和日志保存在集群 `engineering-1220-u08gtI` 下。[文件清单](validation.sha256)只适用于本次存档。重新编译时对象文件和计时日志的摘要可能改变。下面的命令读取原始结果，逐态计算能量差与两两能隙差。

```bash
root=/home/cbwang/bagel-opt-gpu
cas="$root/next/tools/gpu/research/casscf"
cd "$root/engineering-1220-u08gtI"
sha256sum --quiet -c "$cas/checks/validation.sha256"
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
