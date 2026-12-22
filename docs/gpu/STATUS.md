# 功能与验证状态

更新于 2026-12-21。单卡 DF-RHF 和态平均 DF-CASSCF 已能从分子输入运行至收敛。**八例新测的 492 项正式终值及 33 次活性积分完整张量核验全部通过。** 原始数据中四苯乙烯的三次失败保留在下方。

## 轨道外推与算子回归

[新一轮八例对照](../../tools/gpu/research/casscf/stable/profiling/orbital-20261221/README.md)比较同日改前、默认和开启外推的程序。四苯乙烯开启外推后三次均为 82 个宏步和 1,206 个微步。CASSCF 用时中位数 161.72 秒，改前单次 324.62 秒。三次活性积分的完整 Frobenius 误差均为 6.754e−16。改前样本出现积分回退，旧 CPU 参考缺少当前格式的程序记录，计时作为工程对照。

轨道外推由 `casscf_opt.orbital_extrapolation` 显式开启，默认关闭。[技术决策](DECISION.md)与[论文对照](casscf/LITERATURE.md)分别说明数值保护和性能瓶颈。

33 次 GPU 运行对照预先规定的 CPU 参考，36 项 RHF、153 项态能量及 303 项能隙最大绝对误差分别为 6.594e−10、7.567e−10 和 3.610e−10 Eh。各类 `failed` 和 `abs_fallback` 均为零。[完整记录](../../tools/gpu/research/casscf/stable/profiling/orbital-20261221/acceptance/results.json)包含逐步偏差、外推步与相邻态能隙。六例使用历史 CPU 参考，程序记录不全，全组性能审计退出码为 2。萘以 4 线程 CPU 正式验收。历史 8 线程 CPU 仅用于诊断，额外的 2 项 RHF 与 6 项态能量超限。

## 更早的构建回归

同日的 CPU 和 CUDA 构建回归均关闭 SMITH。水分子独立 RHF 的 62 项检查通过，终值差 1.748e−12 Eh。另用 SA5-CAS(8,8) 做 1 次 CPU 和 5 次 GPU 计算。80 项终值与 5 次积分检查全部通过。[重建条件与结果](../../tools/gpu/research/casscf/stable/water-20261221/README.md)记录了具体范围。本次调整终值门限后，八例均复用原始数据。

## 按现行门限复核原始日志

使用[八例输入](../../tools/gpu/research/casscf/stable/inputs/)和原始运行目录 `bench8-CQjGmW/runs`，包含完整的四苯乙烯 CPU 对照。按[现行终值门限](VALIDATION.md) 1e−9 Eh 重读同一批日志，未重跑电子结构计算。下表仅列正式 CPU 参考，能量单位为 Hartree。失败数累计所有复测和正式参考，活性积分按每次 GPU 运行独立统计。

| 体系 | RHF、态、能隙失败数 | 活性积分失败数 | 说明 |
|---|---|---|---|
| 水、富烯、噁唑、反式二苯乙烯 | 各 0 / 0 / 0 | 各 0 | 终值与固定输入检查通过 |
| 环氧乙烷 | 0 / 0 / 0 | 0 | 微步有 1480 和 1483 两种，性能待复核 |
| 四苯乙烯 TPE | 0 / 0 / 0 | 3 | 最大态能量差 6.324e−10，最大能隙差 2.703e−10 |
| 萘 | 0 / 0 / 0 | 0 | 4 线程参考最大态能量差 1.266e−10。8 线程仅用于诊断 |
| 11-顺式 RPSB6 | 0 / 0 / 0 | 0 | 8 线程参考的 RHF 和态能量最大差分别为 6.594e−10、7.245e−10。4 线程通过 |

36 项 RHF 总能量、153 项态能量、303 项能隙均通过，最大绝对误差分别为 6.594e−10、7.245e−10、2.703e−10 Eh。33 次活性积分检查中有 3 次失败。两类检查均无缺测。

本次保存了[逐项差值](../../tools/gpu/research/casscf/stable/recheck-20261221-1e-9/differences.csv)、[耗时和步数](../../tools/gpu/research/casscf/stable/recheck-20261221-1e-9/timing.csv)与[完整记录](../../tools/gpu/research/casscf/stable/recheck-20261221-1e-9/results.json)。旧样本缺少新格式的程序记录，无法据此确认每次使用同一版本。

[早期八例表](../../tools/gpu/research/casscf/stable/README.md)生成时 TPE 尚未完成。随后按 [1e−10 Eh 复核](../../tools/gpu/research/casscf/stable/recheck-20261221/results.json)时有 31 项终值超限。两次复核使用相同的能量值和正式参考，变化来自终值比较门限。

在仓库根目录执行以下命令可以重建结果。输出目录须为空或尚未创建。保留原始运行目录和 CSF 表路径。当前数据因 TPE 积分检查失败返回 1。

```bash
bench=tools/gpu/research/casscf/stable
out=$(mktemp -d "$BAGEL_WORK/scratch/recheck.XXXXXXXX")
python3 -B "$bench/audit.py" "$BAGEL_WORK/bench8-CQjGmW/runs" "$out/report"
```

## 其他覆盖范围

- [DF-RHF](rhf/README.md) 的白化、融合和精度已有独立实验。[精度论文](../../papers/df-rhf-precision/README.md)沿用研究时的 1e−10 Eh 终值比较门限。第五轮复算 77 份收敛记录和 14,093 个非零列，核对原生 FP64 相消尺度、快速缩放的适用条件及固定密度能量响应。第六轮补充修改版 BAGEL 和 GEMMul8 的源码与复算说明，区分从分子输入重跑五组主测和从现有记录重建图表。30 个结果文件和 16 个图件与前版逐字节一致，未重跑电子结构或计时。[修订记录](../../papers/df-rhf-precision/revision-notes.md)列出验证范围和超限对照。
- [CASSCF](casscf/README.md) 的初态、积分和轨道稳定性研究保留 24 次运行，其中 23 次收敛。另有 [23 组对照和 9 组曲率检查](../../tools/gpu/research/casscf/data/README.md)。这些研究改变了物理或数值条件，不能合并到八例统计中。
- [SC-NEVPT2](nevpt2/README.md) 已接入 CPU 分块、四阶图投影、单卡外部收缩和可选 GPU Gram。固定参考态下，七例 15 个根相对原始 CPU 的 45 项总能量、360 个分项和 48 个能隙均通过。包含 RPSB6 的 CAS(12,12) 基态。四苯乙烯另做了基态 CPU 投影与单卡能量对照和完整张量检查。[分项、计时与未覆盖范围](../../tools/gpu/research/nevpt2/README.md)单独记录，默认仍用原始 CPU。
- [CASSCF 与 SC-NEVPT2 的单卡交接](../../tools/gpu/research/nevpt2/FUSION.md)已在八例基态对照旧版单卡。七例各测三次，四苯乙烯一次。微扰耗时的中位数之和从 111.77 降至 10.50 秒，整程从 521.53 降至 419.25 秒。36 项总能量、288 项分量通过。另对照七例独立原始 CPU 微扰，最大总能量差 9.69×10⁻¹¹ Eh。尚缺融合路径的微扰能隙、四苯乙烯原始 CPU 微扰和完整逐步能量诊断。萘的历史 8 线程 CPU 诊断仍从 RHF 超限，4 线程验收通过。
- [XMS-CASPT2 单卡能量](caspt2/README.md)已支持设备 DF 交接、GPU Fock 与跨态 aibj 源项变换。[三次轮换](../../tools/gpu/research/caspt2/DF.md)对照[上一版](../../tools/gpu/research/caspt2/STAGES.md)，同一归档的 PT2 中位秒数为富烯 0.72 → 0.53、环氧乙烷 1.70 → 1.42、噁唑 4.95 → 4.76、反式二苯乙烯 10.47 → 8.34。连续运行的反式二苯乙烯 PT2 为 10.23 → 7.92 秒，整程 21.56 → 18.52 秒。Ozaki II 缩短 K2ext，整段收益未确认，默认关闭。四例归档与 CPU 的 19 个态、44 个能隙及 6,872 项算子对照均通过，11 项子空间对照使用绝对门限。独立 CPU 与 GPU 只从 RHF 起算了富烯和噁唑。噁唑仍有 9 个未收敛宏步的能隙诊断超限，终值通过。梯度和非绝热耦合仍用 CPU。[RDM 模块拆分后复测](../../tools/gpu/research/caspt2/README.md#模块拆分后的回归)中，四例归档的 CPU 和 GPU 态能量各自与拆分前逐项相同。
- [CASSCF 分母复测](../../tools/gpu/research/caspt2/results/ref-2/results.json)中，三例改前、改后各五次，GPU 的共同宏步和收敛能量一致。环氧乙烷的分母中位时间从 0.581 降至 0.563 秒，CASSCF 从 6.92 降至 6.90 秒。富烯、噁唑的 CASSCF 中位数持平。独立 CPU 与 GPU 在环氧乙烷上的迭代轨迹仍有差异，终值通过。这组复测单独统计。
