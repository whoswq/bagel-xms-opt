# XMS-CASPT2 单卡实验

[生产输入与回退条件](../../../../docs/gpu/caspt2/README.md)说明如何启用设备计算。查看最新性能请从[设备 DF 交接](DF.md)开始。**PT2 单独耗时取 `METHOD: SMITH`**，包括积分、RDM、分母、迭代及有效哈密顿量。进程墙钟还包括启动和读取归档。连续作业另有 RHF 和 CASSCF 两个阶段。

## 实验记录

每轮都在同一批作业内交替运行基准程序和候选程序。不同轮次的机器负载和参考程序有差别，请在同一张表内比较。

| 报告 | 主要变化 | 固定归档计时 | 算子核验 |
|---|---|---|---|
| [设备 DF、Fock 与源项](DF.md) | CASSCF 设备交接、共享半变换、aibj 源项、Ozaki II 试点 | [四例](results/df-perf/results.json) | [全量](results/df-check/results.json) |
| [分母、积分与 Schur](STAGES.md) | 跨态复用 CSF 数据、K2ext Gram、大分母、右端和回代 | [四例](results/xms-perf/results.json) | [全量](results/xms-verify/results.json) |
| [A1 常驻迭代](RESIDENT.md) | 设备残差、子空间更新和重启 | [三例](results/a1-small/results.json) · [反式二苯乙烯](results/a1-dz/results.json) | [残差和子空间](results/a1-verify/results.json) |
| [首轮对照](BASELINE.md) | 行列式与 CSF 的密度矩阵、A1 收缩、子空间和参考态分母 | [三例](results/perf/results.json) · [反式二苯乙烯](results/dzperf/results.json) | [首轮核验](results/verify/results.json) |

## 模块拆分后的回归

2026-12-21 将 [CASPT2 的 RDM 批处理](../../../../src/smith/caspt2/cuda/rdm.cu)与 [NEVPT2 的投影](../../../../src/pt2/nevpt2/cuda/gram.cu)分别编译。两者共享 [CSF 双激发内核](../../../../src/pt2/cuda/csf_pairs.cuh)，各自保留对应的三角排列和矩阵乘法。

- [四例归档复测](results/review-check/results.json)中，CPU 与 GPU 各自的全精度 XMS 态能量与拆分前逐项相同。两端的 19 个态、44 个能隙和 6,872 项算子全部通过，11 项子空间核验使用绝对门限。
- [富烯和噁唑整程复测](results/review-flow/results.json)的 XMS 态能量和能隙最大绝对差分别为 7.37×10⁻¹¹ 和 9.60×10⁻¹¹ Eh。噁唑仍有 9 个未收敛宏步的能隙超过诊断门限。此次开启全量核验，性能数据仍取上表的独立计时。
- [独立 CUDA 检查](results/review-operators.txt)六组通过，覆盖 NEVPT2 Gram、Fock、Ozaki II、子空间、残差和分母。CPU 和 CUDA 两个构建均通过 `TEST_SMITH/CASPT2_Opt`、`TEST_FCI/RDM34_CONTRACTIONS` 及 `TEST_FCI/RDM34F_BRA_BATCH`。

## 如何复核

- [bench.py](bench.py)固定 SA-CASSCF 归档，比较 PT2 能量、全部两两能隙和逐态迭代次数。[check_results.py](check_results.py)核对实际后端、设备步数、算子覆盖及回退原因。
- [reference.py](reference.py)单独测 RHF 和 CASSCF。[pipeline.py](pipeline.py)让 CPU 和 GPU 分别从 RHF 收敛到 XMS。[fusion.py](fusion.py)在连续输入下轮换旧程序、主机上传、设备交接和可选的 Ozaki II。
- [完整复现命令](DF.md#复现)包括各输入、程序和输出目录的约定。已有日志可用相同命令加 `--audit` 复查。首次核验失败与其后复查的结果分别保留。运行全量核验时不要将额外的 CPU 对照时间计入性能。
- [验收规范](../../../../docs/gpu/VALIDATION.md)分别判定终值、固定输入算子和中间迭代轨迹。独立运行的噁唑仍有 9 个未收敛 CASSCF 宏步的能隙超过诊断门限，最终能量及能隙通过。

在仓库根目录执行以下命令即可离线复核最新归档报告。最后一条命令需要已启用 CUDA 和 SMITH 的构建，在单卡锁内运行，`out` 指向尚未创建的目录。

```bash
bench=tools/gpu/research/caspt2
(cd "$bench" && python3 -B -m unittest discover)
python3 -B "$bench/check_results.py" "$bench/results/df-check/results.json" \
  --variant resident --gram fulvene oxirane ox dz --extended
python3 -B "$bench/check_results.py" "$bench/results/df-perf/results.json" --variant resident --gram ox dz
bash "$bench/check_cuda.sh" "$build" "$out"
```

[check_cuda.sh](check_cuda.sh)使用构建目录的对象和链接参数，运行共享的双激发 Gram、Fock、K2ext、子空间、残差及分母检查。没有 GEMMul8 时核对 FP64 回退，没有 cuSOLVER 时标记分母检查为跳过。分子归档对照另行验证 CASPT2 的 CSF 排列和跨态复用。
