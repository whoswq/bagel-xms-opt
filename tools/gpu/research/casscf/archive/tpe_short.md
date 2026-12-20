# TPE 单卡 SA2-CASSCF 短程评估

完整收敛的五套体系见 [RHF 与 CASSCF 能量基准](../energy_suite.md)，包含 8 核 CPU 对照、单卡分步计时、精度、显存和自适应调度。也可以[按体系筛选结果](../energy_suite.html)。[GPU 轨道迭代对照](iteration.md)单独测量每次宏迭代，包含微迭代和轨道更新。以下保留前一版的短程数据，计时范围不同。

同一套 TPE SA2-CAS(8,8)/aug-cc-pVDZ 输入，固定 3 次宏迭代。单卡正式程序的进程墙钟中位数从 **19.742 s 降到 15.801 s**，缩短 20.0%。其中 CASSCF 段从 **6.045 s 降到 5.805 s**，缩短 4.0%。优化前后的 GPU 结果在逐步对照中一致。CPU 和 GPU 的独立短程计算仍未通过项目精度门限。[逐次记录](assessment.json)包含计时、误差、失败数和构建校验值。

## 本轮改动和对照

2026-12-19 在一张 RTX 3090 上交叉运行。下表前三行使用带逐步能量记录的程序，按三种配置的六个排列各跑一组，每组中每种配置各出现一次。末两行使用未插入诊断代码的正式程序，交替先后顺序跑四组。时间单位为秒，各列分别取中位数。前处理为同一次运行的 MOLECULE 与 HF 计时之和。进程墙钟还包含启动、退出等开销。

| 版本 | 次数 | 前处理 | 分母源收缩 | 精确分母 | CASSCF 段 | 进程墙钟 |
|---|---:|---:|---:|---:|---:|---:|
| 优化前，逐步记录 | 6 | 12.330 | 0.505 | 0.8890 | 6.035 | 19.650 |
| 仅更新编码，逐步记录 | 6 | 12.295 | 0.287 | 0.6710 | 5.745 | 19.381 |
| 编码与调度，逐步记录 | 6 | 8.620 | 0.287 | 0.6720 | 5.795 | 15.749 |
| 优化前，正式程序 | 4 | 12.330 | 0.505 | 0.8895 | 6.045 | 19.742 |
| 编码与调度，正式程序 | 4 | 8.625 | 0.287 | 0.6725 | 5.805 | 15.801 |

**主机 DF 调度。** 在[单卡 RHF 流水线](../../../../../src/scf/hf/cuda/job.cc)中，主线程执行 CUDA 积分准备和 J/K 构造时，其余 OpenMP 线程从[原有任务队列](../../../../../src/df/df.h)领取三中心积分。主线程保留 MPI 和 CUDA 操作，CPU 对角化仍能使用整个线程组。六次完整调度都在交接前完成了全部 1,151,444 个任务，最后等待最多 1.55 μs。设置 `gpu.overlap_cas_df=false` 可单独关闭这一项。仅有 HF 的输入不会启动该队列。

本次保留约 13.93 GB 的原始主机三中心张量。RHF 筛选后保留 275,961 个 AO 对，CAS 需要全部 303,031 个 AO 对，且[活性半变换](../../../../../src/ci/fci/mofile.cc)仍读取原始积分。直接沿用 RHF 的压缩白化结果会缺列。新的调度按主机内存预算为原始张量和度量预留空间。

**分母源投影。** [18 模编码](../../../../../src/multi/casscf/cuda/ozaki/source.cuh)按收缩维度优先处理相邻分块，超长面板沿网格第三维拆分。[已有选择逻辑](../../../../../src/multi/casscf/cuda/resident.cuh)在当前设备上核对编码和缩放指数，并实测耗时选用自定义实现或库实现。独立 Nsight Systems 记录中，`dn18::pack` 三步的内核执行时间从 311.57 ms 降至 87.39 ms。实现没有 GPU 型号分支。编码器额外通过了 `sm_80` 和 `sm_90` 的编译检查，仅在 `sm_86` 上实测。

六组对照中，两项改动一起启用时，进程墙钟和 CASSCF 段均短于优化前。前处理由 12.330 s 缩短至 8.620 s。只改编码时 CASSCF 中位数为 5.745 s，加入主机调度后为 5.795 s，主机调度的收益集中在 CASSCF 之前。18 次记录按 100 ms 间隔采样，整卡占用峰值均为 18,915 MiB。

**迭代保持不变。** 三组逐步记录中的 6 个态能量、3 个能隙、每步轨道与 CI 残差全部一致，能量和能隙 `failed=0`、`abs_fallback=0`。28 次 HVP、33 次半变换以及 CI 和半正则化工作量一致。首步 15 个中间量逐字节一致，包含 RDM、轨道梯度、分母、试探步和更新后的 MO。另用完整串行 DF 对照正常调度及强制留尾两种情况。后者仅在 GPU 准备阶段安排重叠，剩下的 933,584 个任务全部在交接前完成。两组数据分别与串行参考逐字节一致，每组核对完整三中心张量和度量逆平方根共 1,749,068,160 个 FP64 数，`failed=0`、`abs_fallback=0`。这些检查只验证本轮改动。

**更早的 GPU 版本。** 为分清上轮余数重构（CRT）融合的影响，在改动编码和主机调度前，用同一个程序交替运行 8 组两步对照。分离 CRT 和自动选择路径的 CASSCF 中位数同为 4.45 s，整进程分别为 18.116 和 18.084 s。自动路径热态响应均值的中位数从 74.50 降至 72.98 ms，8 组都更快，响应累计从 1.395 降至 1.372 s。17 次 HVP 和两态能量相同。这一组只检验 CRT 路径，不能与三步时间直接相减。

## 输入和计时口径

使用[项目原有单体输入](../../../inputs.py)，C₂₆H₂₀，176 个电子，aug-cc-pVDZ / aug-cc-pVDZ-JKFIT，778 个球谐 AO，2876 个辅助函数。84 个闭壳层、8 个活性、686 个虚轨道，63,784 个非冗余轨道旋转。活性轨道编号从 1 开始，为 80、86、87、88、104、109、111、112。等权平均两个单重态，使用 1,764 个单重态 CSF，对应 4,900 个行列式。这是合成的测试构型，未验证其活性空间沿光化学路径的适用性。

单 MPI 进程，Xeon Silver 4310，OpenMP 与 MKL 各设 12 线程。GPU 0 有 24,576 MiB 显存，CUDA 12.9，GEMMul8 3.5.7 使用[项目的紧凑布局](../../README.md)。每次从独立进程启动，同一 GPU RHF 流水线采用 18/12/12 模数、DIIS 历史长度 5。第 30 步 RHF 能量为 −996.30033648850394 Eh，残差为 7.16e−13。另一次纯 CPU 原始 DF-RHF 试跑在第 46 轮后仍未达到 1e−12，已停止，未计入表中。首步诊断另行核对了初始 MO 系数。

`maxiter=3` 和 `conv_ignore=true` 只截断外层 CASSCF。取每轮轨道更新前的两个本征值，独立计算同轮能隙。最后一轮后仍会更新轨道、半正则化并重建 CI。比较用的 `METHOD: CASSCF` 包含这些开销，CPU 首次 CI 积分变换发生在求解器计时前。直接拿 `CASOPT_PROF total` 比较两者会遗漏部分工作。三轮轨道梯度 RMS 从 5.15e−4 降到 2.95e−4、4.09e−5，CI 最大 RMS 为 9.65e−9、2.90e−9、8.66e−9。轨道优化尚未收敛，本次未测核梯度、力、维里、NAC 或 XMS-CASPT2。

## 本轮改动前的后端对照

| CASSCF 路径 | 次数 | METHOD CASSCF / s | 进程墙钟 / s | 对 CPU 的态能量最大差 / Eh | 能隙最大差 / Eh |
|---|---:|---:|---:|---:|---:|
| CPU，原有首次 CI 路径 | 1 | 77.17 | 90.99 | 参照 | 参照 |
| GPU 原生 FP64 | 1 | 44.68 | 58.34 | 2.51e−7 | 2.62e−7 |
| GPU Ozaki II，常规 18 模、试探 13 模 | 3 | 6.03 | 19.70 | 3.60e−8 | 8.80e−9 |
| 仅将 GPU 初始 AO 白化改为原生 FP64 | 1 | 14.56 | 28.35 | 2.51e−7 | 2.62e−7 |

初始测量的 Ozaki II 三次分别为 6.18、6.03、5.94 s，逐步能量一致。三步均使用相同求解设置，HVP 次数为 9、8、11，CSF Davidson 迭代次数为 10、8、8，累计 57 次 Davidson σ 和 6 次残差复核 σ，末尾另有 19 次半正则化相关 σ。GPU 计数为 33 次半变换和 28 次试探响应。未触发 CI Schur 分支。

相同源码重新编译后，三步的 CPU CASSCF 为 77.07 s，原生 GPU FP64 为 44.93 s，Ozaki II 的另三次中位数为 6.00 s。CPU 只接手 CASSCF，各组均从同一套 GPU RHF 轨道开始。

## 现有热点与暂停点

| 完整优化后 | 三步中位数 / s | 占 CASSCF 段 | 说明 |
|---|---:|---:|---|
| 微迭代 | 2.344 | 40.4% | 其中 J/K/Q 响应 2.195 s，AH 子空间更新 0.010 s |
| DF 初始化 | 0.967 | 16.7% | 三角 AO 上传、白化和准备 |
| CI 积分变换 | 0.815 | 14.1% | 含闭壳层 Fock 和异步活性半变换 |
| 精确分母 | 0.672 | 11.6% | 源收缩 0.287 s，虚轨道投影 0.299 s，活性项 0.085 s |
| 半正则化与末尾 CI | 0.545 | 9.4% | 每次进程只做一次 |
| 活性 Fock 和 Q | 0.241 | 4.2% | 复用闭壳层和活性半变换 |
| CI 求解与 RDM | 0.102 | 1.8% | 复用上一轮波函数 |
| 轨道更新 | 0.027 | 0.5% | 低秩旋转 |

计时有父子嵌套和异步重叠，不能逐项相加。另一次独立的 Nsight Systems 记录中，求解器区间为 5.796 s，GPU 内核执行区间并集为 4.551 s。28 次微迭代中主机与 GPU 之间的拷贝只占 1.52 ms。

1. **最大的剩余开销是响应半变换。** [融合响应](../../../../../src/multi/casscf/cuda/resident.cuh)已合并 84 个闭壳层和 8 个活性轨道。微迭代中 `load_mma::multiply` 的内核时间并集为 1.490 s。固定 778 个 AO、168 个辅助函数和 92 列的单块测试中，原实现为 2.767 ms，改异步等待为 2.830 ms，改变收缩维度上的排列为 2.777 ms，两者同时改为 2.841 ms。三种尝试均未保留。没有改动迭代算法、预条件器、收敛判据或计算精度。
2. **进一步复用 DF 要先解决数值一致性。** 当前 [CASSCF 初始化](../../../../../src/multi/casscf/cassecond.cc)仍从主机上传三角数据并白化。下一阶段应先核对未筛选的 AO 对、度量投影和 CI 用的活性对积分，再评估共用张量能省下的传输及计算。当前数据不能说明跨构型复用的收益。
3. **SA 响应和动力学还需单独测量。** [CPU CPCASSCF](../../../../../src/grad/cpcasscf.cc)已有多右端处理，后续可检验多个 Z 向量能否共享编码和投影。当前 [GPU 入口](../../../../../src/run_bagel.cc)只覆盖单进程的能量任务。CAS(8,8) 下 CI 求解与 RDM 在这次测试中占比很小，更大活性空间应独立测试。

## 如何理解精度门限

按[当前验收规则](../../../README.md#accuracy-criteria)，收敛后的每个态能量和能隙逐项检查绝对误差 ≤ 10⁻¹⁰ Eh。未收敛的逐步能量和能隙采用 10⁻¹⁰ 相对容差和 10⁻¹² Eh 绝对下限，偏差仅作轨迹诊断。下表保存历史判据和原始统计。

对固定输入的算子和同一后端的代码改动，建议保留现有门限。未收敛时，独立迭代的误差也包含轨道与 CI 路径的差异，单凭这样的短跑无法判断算子误差。下表仍按项目原有规则记录。每个对象分别满足 $\|x-y\|\leq\max(10^{-12}\max(\|x\|,\|y\|),10^{-12})$ 才通过。态能量与能隙按标量比较，内部矩阵或张量使用完整 Frobenius 范数。下列态能量与能隙对照的 `abs_fallback` 均为 0，非零 `failed` 均表示未验收。

| 三步逐项对照 | 态能量 failed / 6 | 能隙 failed / 3 | 能隙最大差 / Eh |
|---|---:|---:|---:|
| CPU CASSCF 与 Ozaki II | 6 | 3 | 8.80e−9 |
| CPU CASSCF 与 GPU 原生 FP64 | 6 | 3 | 2.62e−7 |
| 原生 GPU 与仅初始 AO 白化用原生 FP64 的 GPU | 0 | 3 | 2.24e−11 |
| 都先用 CPU 白化并推迟首次 CI，随后各自走 CPU、GPU | 4 | 3 | 2.83e−9 |
| 上一行再将 GPU 活性半变换改为先白化 | 0 | 3 | 1.48e−11 |

**同一个相对门限在不同对象上含义不同。** 约 −996 Eh 的态能量允许约 9.96e−10 Eh，而约 0.2 Eh 的能隙受绝对下限约束，只允许 1e−12 Eh。若假设相对门限改为 1e−10、绝对下限不变，默认 CPU 与 Ozaki II 的态能量会全过，仍有一个能隙超限。不能从总能量通过推断激发能通过。

**白化的误差取决于求和方式。** 对同一 FP64 度量逆平方根和原始三中心积分，抽取 24 个 AO 对，逐列检查全部 2876 个分量。用主机 binary128 做乘加，再舍入到 FP64 作为参照。它只验证给定输入的矩阵乘法，不覆盖度量构造、筛选或其他 AO 对。该构型的辅助度量有两个方向被剔除。

| 初始白化 | 最大列范数差 | failed / 24 | abs_fallback |
|---|---:|---:|---:|
| MKL FP64 | 3.47e−11 | 10 | 13 |
| 原生 GPU FP64 | 4.42e−11 | 11 | 13 |
| Ozaki II 18 模 | 1.17e−16 | 0 | 0 |

只替换初始白化，GPU 两路径之间的最大态能量差从 2.52e−7 降至 2.51e−11 Eh。抽样显示原生 FP64 在这个乘积上也存在明显的消去误差。不能用单一后端的名称判定哪一组结果更接近参考值。

**CI 与轨道响应中的活性积分仍有偏差。** 首步快照中，CPU 与默认 GPU 的初始 MO 和 CI 双电子积分相同，轨道梯度范数差为 1.60e−6。统一 CPU 白化和首次 CI 构造时机后，闭壳层 AO Fock 范数差仅 4.29e−13，投影到活性空间的单电子积分已相差 2.36e−11。对齐自然轨道符号后，[GPU 活性半变换](../../../../../src/multi/casscf/cuda/df/active.cuh#L26)使用 $M(BA)$，[CPU](../../../../../src/casopt/df_projected.h#L158) 使用 $(MB)A$，这里 $M$ 是度量逆平方根，$A$ 是活性轨道系数。让 GPU 也先白化，首步轨道梯度差从 5.36e−7 降至 6.98e−10，仍未通过。同时，GPU 的 $L_{AA}^T L_{AA}$ 与旋转到自然轨道基底的 CI 积分之间的范数差从 1.06e−10 增至 3.88e−8。两版 GPU 在默认路径上均未通过这一内部一致性检查。仅改变活性半变换次序没有解决问题，未用于正式程序。

## 早期容限诊断与算子回归

以下为本轮优化前的独立敏感性测试。每次只改测试输入里的一个内层选项，外层仍为三步。正式对照全部使用相同的默认设置。下表只比较调用次数和数值，调试时有后台编译。能隙偏移取相对默认路径三步的最大绝对差。

| 内层设置 | 各步 HVP 数 | 各步 CI 迭代数 | 第三步轨道梯度 RMS | 最大能隙偏移 / Eh |
|---|---|---|---:|---:|
| 默认 | 9 / 8 / 11 | 10 / 8 / 8 | 4.0873e−5 | 0 |
| `thresh_fci=1e-10` | 9 / 8 / 9 | 13 / 10 / 11 | 4.0873e−5 | 1.07e−9 |
| `thresh_fci=1e-12` | 9 / 8 / 9 | 17 / 13 / 14 | 4.0873e−5 | 1.09e−9 |
| `thresh_microstep=5e-4` | 8 / 6 / 8 | 10 / 8 / 8 | 4.0952e−5 | 3.41e−6 |
| `thresh_microstep=1e-3` | 7 / 6 / 7 | 10 / 8 / 8 | 4.0966e−5 | 2.38e−6 |

默认 CI 阈值为 1e−8，微迭代步长系数为 1e−4。只把 CI 阈值从 1e−10 收紧至 1e−12，第三步能隙仍变化 3.87e−11 Eh。这已经大于项目要求的小能隙绝对容差。三步梯度相近也不能保证能隙相近。

固定同一份白化 DF、RDM 和 8 个真实 TPE 试探向量后，Ozaki II 与原生 GPU FP64 的 16 个闭壳层和活性响应块最大范数差为 2.64e−13，`failed=0`，`abs_fallback=1`。[小张量](../checks/check.cc) 54 项和[调度与缓存](../checks/check_schedule.cc) 72 项均为 `failed=0`、`abs_fallback=0`。另外复测了编码、矩阵乘面板和流式归约。这些结果覆盖局部响应算子，不能代替跨后端的 CASSCF 验收。

建议保留严格的固定输入回归，三步短跑独立记录耗时、迭代数和残差。要为生产动力学制定容限，应先在相同 DF 近似下用更紧的收敛计算定标，再分别检查能量差、逐原子三维力和相位对齐的 NAC。接近简并时还需检查态子空间重叠。此次没有修改验收规则。

## 复算

从仓库根目录开始，先按[单卡说明](../../../README.md)和[实验环境](../../README.md)完成带 GEMMul8 的 CUDA 构建。保留相同的 MPI、MKL、CUDA、Boost 和 BAGEL 运行环境。生成 CSF 表需要 NumPy 和 SciPy。从完整 CUDA 构建目录链接诊断程序，所有 `probe_*` 字段仅供该程序使用。

```bash
repo=$PWD
study=$repo/tools/gpu/research/casscf
work=$(mktemp -d)
build=$repo/build-oz2
bash "$study/../build.sh" "$build" "$work/driver" probe
python3 -B tools/gpu/inputs.py "$work"
python3 -B tools/csf_table/generate_bgcsf.py --norb 8 --nelec 8 --out "$work/cas8.bgcsf"
cd "$work"
export CUDA_VISIBLE_DEVICES=0 I_MPI_FABRICS=shm OMP_NUM_THREADS=12 MKL_NUM_THREADS=12
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE OMP_PLACES=cores OMP_PROC_BIND=close OMP_STACKSIZE=256M
python3 -B - <<'PY'
import json
from pathlib import Path
for name in ['host', 'native', 'fast1', 'fast2', 'fast3', 'serial', 'packed-cpu', 'packed-gpu']:
    d = json.loads(Path('tpe1-casscf.json').read_text())
    cas = d['bagel'][2]
    cas.update(maxiter=3, conv_ignore=True, maxiter_fci=100)
    if name in ('host', 'native'):
        cas['probe_cas'] = 'cpu' if name == 'host' else 'native'
    if name == 'serial':
        d['bagel'][0]['gpu']['overlap_cas_df'] = False
    if name.startswith('packed-'):
        cas['probe_host_df'] = name.split('-')[1]
    run = Path(name)
    run.mkdir()
    (run/'cas8.bgcsf').symlink_to('../cas8.bgcsf')
    (run/'input.json').write_text(json.dumps(d))
PY
for d in host native fast1 fast2 fast3 serial packed-cpu packed-gpu; do
  (cd "$d" && python3 -B "$study/../time_gpu.py" run.log ../driver/probe input.json >time.json) || exit 1
done
python3 -B "$study/summary.py" --short fast1 fast2 fast3 serial >repeat.json
python3 -B "$study/summary.py" --short host native fast1 fast2 fast3 packed-cpu packed-gpu >report.json
```

[汇总工具](../summary.py)使用第一个目录作参照，拒绝混用不同物理输入、RHF 结果和缺步日志。有任一精度失败时仍输出 JSON，退出码为 1。本次最后一条命令应返回 1。常规计时关闭以下额外诊断。`--short` 允许只改变 `gpu.overlap_cas_df`，并核对 `CUDA_HOST_DF` 任务数和等待时间。旧版本、正常串行和其他回退均可能没有这条记录。

- 集群归档中的 `before/production.tar.gz` 只含两项优化前的七个源文件。将其解压到同一源码的独立副本，在各自树中用相同开关构建，可复算完整交叉对照。目录顺序和逐次计时见 [数据](assessment.json) 中的 `scheduling_and_encoding`。复算上一次 CRT 对照时，用优化前副本的 `crt_switch` 诊断程序，设 `maxiter=2`，分别设置 `BAGEL_PROBE_SEPARATE_CRT=1` 和取消该变量。只有测试程序读取这个变量。
- [编码对照](../checks/check_encode.cu)的 `--exhaustive` 包含 2,097,121 行的跨网格测试，需约 5 GiB 空闲显存。常规测试只使用小面板。运行小张量测试时使用 `check ozaki`，同时覆盖原生 FP64 和 Ozaki II。
- 首步中间量使用 `maxiter=1` 和 `probe_dump=true`。各目录的 `macro0.bin` 由 `--short` 读取，比较时只修正对应自然轨道的符号。白化核查另用 `maxiter=1` 和 `probe_white_check=true`，要求宿主编译器支持 binary128，需额外的主机三角张量。两组均使用同一开关分别重跑参照与候选。
- 在不同输出目录分别构建 `native_white` 和 `packed_active`，用与原始测试相同的输入运行同名程序。前者只修改初始 AO 白化，后者只更改轨道活性半变换。要复现最后一行精度对照，后者使用 `packed-gpu` 的输入，与 `packed-cpu` 比较。
- `trace` 构建需要 NVTX 头文件。用 `nsys profile --trace=cuda,nvtx --sample=none` 记录独立进程，导出 SQLite，再运行 `python3 -B "$study/../trace_pipeline.py" --casscf audit.sqlite`。内核按完整命名空间合并，时间取区间并集。
- [capture.py](../checks/capture.py) 生成用于捕获试探向量的 CASSecond 翻译单元。[replay.py](../checks/replay.py) 生成带 CUDA 事件的独立[回放程序](../checks/replay.cc)。对同一个 `trial.bin` 依次运行 `reference` 和 `test`，在同一目录读取 `fp64.bin`。集群保留一套复用样本。输入、小型日志和 Nsight SQLite 一并压缩保存在集群的 `archive/tpe-sa2-1219.tar.gz`，首步矩阵快照按需重建。
