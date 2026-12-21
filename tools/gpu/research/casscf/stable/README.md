# 单卡 RHF 与态平均 CASSCF 性能基准

> 下表为四苯乙烯 CPU 作业完成前的历史快照。[原日志复核](../../../../../docs/gpu/STATUS.md)已纳入该对照。按 1e−9 Eh 比较，492 项正式终值全部通过，四苯乙烯的活性积分有 3 次超限。[新一轮实测](profiling/orbital-20261221/README.md)单列轨道外推、算子回归与完整计时。

[水分子回归](water-20261221/README.md) · [八例复核，1e−9 Eh](recheck-20261221-1e-9/results.json) · [历史复核，1e−10 Eh](recheck-20261221/results.json)

这里统一维护八个体系。各例均从分子输入独立求解闭壳层 RHF，经 `active_guess` 生成指定大小的活性空间，再做等权单重态 CASSCF、半正则化和 CI 复核。CPU 和 GPU 共用几何、基组、选轨规则、态数和收敛条件。每个体系只维护[一份输入](inputs/)，点击表中名称即可查看。

<!-- BEGIN CASES -->
| 体系与输入 | 方法与基组<br>AO / 辅助函数 | CPU 线程数 / 总耗时（s） | GPU 主机线程<br>完成 / 计划 | GPU 步数<br>RHF / 宏步 / 微步 | GPU 耗时（s）<br>RHF / 初猜 / CASSCF / 总计 | GPU 终值（Hartree）<br>RHF、S₀ 起各态 | CPU/GPU 最大绝对误差（Hartree）<br>RHF / 各态 / 能隙 | 验收 |
|---|---|---:|---:|---|---|---:|---|---|
| [水](inputs/watertz.json) | SA5-CAS(8,8)<br>cc-pVTZ<br>58 / 139 | 4 / 1.28 | 4<br>5 / 5 | 15/9/48 | 0.940 / &lt;0.005 / 0.440 / 2.010 | -76.054532742632<br>-76.087708839006<br>-75.818189775498<br>-75.748959849245<br>-75.733070195440<br>-75.661899369278 | 2.274e-13 / 2.558e-13 / 2.416e-13 | 通过 |
| [富烯](inputs/fulvene.json) | SA3-CAS(6,6)<br>cc-pVDZ<br>114 / 558 | 4 / 3.16 | 4<br>5 / 5 | 25/5/34 | 1.330 / 0.020 / 0.300 / 2.180 | -230.641847497016<br>-230.720840823016<br>-230.579612836008<br>-230.512336499639 | 1.876e-12 / 4.320e-12 / 5.969e-13 | 通过 |
| [噁唑](inputs/ox.json) | SA8-CAS(12,10)<br>aug-cc-pVDZ<br>142 / 526 | 8 / 52.60 | 8<br>5 / 5 | 24/11/83 | 0.890 / 0.020 / 1.610 / 3.020 | -244.646181108308<br>-244.688021202462<br>-244.462185398914<br>-244.433409986111<br>-244.426264975621<br>-244.412875052109<br>-244.408039382322<br>-244.389989238089<br>-244.383225562662 | 2.274e-13 / 4.334e-11 / 4.758e-11 | 通过 |
| [环氧乙烷](inputs/oxirane.json) | SA3-CAS(6,7)<br>aug-cc-pVTZ<br>230 / 496 | 4 / 35.57 | 4<br>5 / 5 | 18/146/1480, 18/146/1483 | 1.500 / 0.050 / 12.570 / 14.720 | -152.927721339931<br>-152.968699251375<br>-152.741235585356<br>-152.728600026785 | 7.105e-13 / 4.377e-12 / 4.547e-12 | 步数不一致 |
| [反式二苯乙烯](inputs/dz.json) | SA5-CAS(10,10)<br>cc-pVDZ<br>256 / 1256 | 8 / 202.08 | 8<br>5 / 5 | 24/61/529 | 2.230 / 0.060 / 15.820 / 18.660 | -537.170001417108<br>-537.267047880899<br>-537.093668782455<br>-537.056213891205<br>-537.047106867711<br>-537.027801908803 | 2.274e-12 / 5.593e-11 / 6.935e-12 | 通过 |
| [四苯乙烯](inputs/tpe.json) | SA3-CAS(10,10)<br>aug-cc-pVDZ<br>778 / 2876 | — | 4<br>3 / 3 | 27/175/2456 | 34.930 / 0.840 / 358.380 / 396.320 | -996.300336367478<br>-996.389816012661<br>-996.180065114279<br>-996.169532507384 | — / — / — | 积分张量超限、CPU 缺测 |
| [萘](inputs/naphthalene.json) | SA3-CAS(10,10)<br>aug-cc-pVTZ<br>644 / 1408 | 4 / 147.89<br>8 / 95.37（诊断） | 4<br>2 / 2 | 19/5/26 | 4.170 / 0.445 / 2.815 / 8.065 | -383.473840282598<br>-383.591675191096<br>-383.441981537761<br>-383.376169660493 | 6.821e-13 / 1.266e-10 / 3.092e-11<br>4.251e-09 / 4.040e-09 / 2.024e-11（诊断） | 通过 |
| [11-顺式 RPSB6](inputs/rpsb6.json) | SA3-CAS(12,12)<br>cc-pVDZ<br>468 / 2276 | 8 / 1051.84<br>4 / 1113.48 | 4<br>3 / 3 | 28/32/288 | 10.630 / 0.250 / 46.700 / 58.390 | -868.107395316158<br>-868.237613176507<br>-868.110890087862<br>-868.072082598926 | 6.594e-10 / 7.245e-10 / 4.206e-12<br>6.821e-12 / 3.809e-11 / 2.046e-12 | 通过 |
<!-- END CASES -->

[分步耗时、残差与各态终值](results/timing.csv) · [逐项能量与能隙对照](results/differences.csv) · [运行条件、选轨与验收详情](results/results.json)

[GPU CASSCF 优化与剖析](profiling/README.md)沿用本页输入和 CPU 参考，单独记录代码改动、耗时与数值回归。四苯乙烯只测第 0 至 2 个宏步。短程结果不写入上表。

本轮使用 Xeon Silver 4310 和单张 RTX 3090（GPU 0，24 GiB）。GPU 作业串行，部分 CPU 参考和验证作业与 GPU 主机线程共享物理核，因此耗时包含资源竞争。原始日志保存在集群的 `$BAGEL_WORK/bench8-CQjGmW/runs/`。

**萘以 4 线程 CPU 结果为正式参考。** 8 线程 CPU 的能量、能隙、残差、计时和超限次数均保留作诊断。4 线程参考缺失或未收敛时，验收失败。RPSB6 的 8 线程与 4 线程参考均参与验收。两份 CSV 的 `role` 列用 `acceptance` 标记正式验收，用 `diagnostic` 标记诊断。JSON 的 `references` 字段按参考分别统计，`checks` 只汇总正式验收项。

GPU 能量列列出首个完整样本，依次为 RHF 和按能量升序排列的各态，显示到小数点后 12 位。验收使用日志的完整精度。耗时分别取各次有效测量的中位数，单位为秒。总耗时还包括进程启动、分子与积分准备等，计时不含等待 GPU 锁的时间。表中宏步包含第 0 步和末次收敛检查。单个 GPU 样本只能用于诊断。未完成或无效的作业保留在核验记录中，不以零秒代替。

[启动器](run.py)按 CPU 亲和性设置 OpenMP 和 MKL 线程数。每例计划的 GPU 主机线程和重复次数由[配置](settings.py)指定。CPU 参考和 GPU 主机线程可不同，表中的总耗时不直接代表同核数下的加速比。复测要求同一体系各次 GPU 的设备、可执行文件、线程配置及 RHF、宏步、微步、拒绝步数一致。复测不足或步数不同均单独标记。设备 UUID 仅用于对照原始日志与运行条件，写入共享报告时移除。

## 选轨与物理设置

全部八例使用[同一初猜模块](../../../../../examples/active_guess/README.md)，替代人工指定的活性 MO 编号。孤对和 σ/σ* 先保留，π 目标按 AVAS 投影筛选，超额或不足时按前线轨道能量截取或补齐。每个作业的 `guess.json` 记录选轨来源、权重及补入轨道。AVAS 权重阈值仅用于筛选，纯定向目标不会额外参与筛选。

- 水指定面外 p 孤对、面内 sp² 孤对和两条 O–H 键。环氧乙烷指定一个面外氧孤对和两条 C–O 键。
- 富烯分别指定五元环和环外碳的局部 π 方向。噁唑取五元环 π 方向和 O、N 的面内孤对。萘取十个碳原子的面外 p 轨道。二苯乙烯和四苯乙烯分别按各苯环与中心双键定义局部 π 平面。
- N-甲基质子化视黄醛席夫碱（RPSB6）取 11-顺式。坐标源于 AmberTools 25 的 `AmberTools/src/quick/test/grad_rpsb_meoh_rhf_321g.in` 中前 54 个量子区原子，保留原顺序和 Å 坐标，去除外部点电荷。原文件 SHA-256 为 `d9de6907f3131ce9bb8bd976c4be1e8dc51add9248aedb111a2ac8a17f9b6d05`。分子组成为 C₂₁H₃₂N⁺，电荷 +1，164 个电子，76 个非活性双占轨道。按 1 起算，原子 15–18 的 C10–C11=C12–C13 二面角绝对值约为 1.95°。C5–C15 和 N 分别对应原子 10–20 和 2。用每个中心及其两个邻原子确定局部 π 平面，两端分别采用原子 9 和 1。

每例采用对应轨道基组的 JKFIT 辅助基组。CPU 输入由同一模板移除 `molecule.gpu` 并开启 `hf.compensated_df`。CPU 和 GPU 都从 RHF 开始。水和萘显式指定 `molecule.thresh_overlap=1e-10`，其余六例使用默认值 1e-8。八例的 RHF 块均使用默认的 `hf.thresh_overlap=1e-8` 和 `hf.diis_size=5`。

## 本轮的数值设置

- 八例均用 `probe`。GPU 采用驻留 RHF、CPU 参考度量及求逆（`reference_metric=true`、`metric_inverse=cpu`）并复用 DF。RHF 的 Ozaki II 度量收缩和交换收缩都设为 20 模。GPU 日志中 CASSCF 的配置为 `OzakiII-18 trial_moduli=13`。`adaptive_precision` 和 `cumulative_recovery` 取默认值 `false`。这些后端选项与下文的迭代门限相互独立。
- 误差列只比较本轮的 CPU 与 GPU。每行对应 CPU 列同一行的线程数，依次列出所有单卡样本的 RHF、各态能量、两两能隙最大绝对误差，单位为 Hartree。各态按能量升序配对。积分张量和复测步数单独核验。

## 停止条件与验收

- RHF 以残差 RMS 为准，`hf.thresh=1e-11`、`hf.maxiter=100`。初猜投影权重筛选线为 `active_guess.threshold=0.2`。
- CASSCF 轨道梯度 RMS 使用 `casscf.thresh=1e-10`、`casscf.maxiter=200`。CI 基础门限和单次上限分别为 `thresh_fci=1e-10` 和 `maxiter_fci=100`。求解器在接近收敛或前一步使用 Schur 耦合后会收紧至 5e−12。
- 微迭代使用 `thresh_micro=1e-10`、`thresh_microstep=1e-4`、`maxiter_micro=100`。基础容差取残差门限与步长乘以步长系数两者中的较大者。启用二阶优化器的自适应微迭代。
- CPU 与 GPU 都须满足输入的收敛条件。RHF 总能量、各态能量和全部两两能隙按**绝对误差不超过 1e−9 Hartree** 逐项验收。每对能隙分别在各后端由未舍入的态能量之差计算。各类独立统计 `failed`，缺测、无效或未收敛均判失败。最终能量的 `abs_fallback` 恒为零。
- 对共同的未收敛宏步，按 $\max(10^{-10}\max(|a|,|b|),10^{-11})$ Hartree 分别记录态、能隙的最大绝对偏差和超限步数。每个类别每步最多计一次，超限不计入最终能量验收。旧报告保留生成时的 1e−12 Hartree 绝对提示线。
- 固定输入的活性空间双电子积分采用[完整四指标张量的 Frobenius 范数](../../../../../src/multi/casscf/cuda/df/raw_methods.cuh)，门限为 $\max(10^{-12}\max(\lVert A\rVert_F,\lVert B\rVert_F),10^{-12})$。仅靠绝对门限通过的次数另记为 `abs_fallback`。

## 在集群复跑

从仓库根目录开始，先按 [GPU 编译说明](../../../../../docs/gpu/REFERENCE.md)加载环境并编译 CUDA 版 BAGEL。将 `build` 设为构建目录的绝对路径。用带 NumPy 和 SciPy 的 Python 3.10 或更高版本生成 CSF 表，运行时只需标准库。诊断程序记录全精度 RHF、各次宏迭代和收敛能量。

```bash
root=$BAGEL_WORK
work=$(mktemp -d "$root/benchmarks/bench8.XXXXXXXX")
bench="$PWD/tools/gpu/research/casscf/stable"
exe="$work/diag/probe"
lock="$root/.gpu0.lock"
mkdir -p "$work/tables"
bash tools/gpu/research/build.sh "$build" "$work/diag" probe
python3 -B "$bench/test_stable.py"
for item in 6:6:cas6 6:7:cas6-7 8:8:cas8 10:10:cas10-10 12:10:cas12-10 12:12:cas12-12; do
  IFS=: read -r nelec norb name <<< "$item"
  OPENBLAS_NUM_THREADS=1 python3 -B tools/csf_table/generate_bgcsf.py \
    --nelec "$nelec" --norb "$norb" --out "$work/tables/$name.bgcsf"
done
```

每个体系先运行一次 CPU 参考，再用同一套程序独立启动各次 GPU 作业。以下命令按单进程、单卡执行。核号可按实际机器调整。每个批次使用新目录，CSF 表路径在复核时须仍可访问。

```bash
run_bagel_group() {
  local cores=$1 backend=$2
  shift 2
  taskset -c "$cores" python3 -B "$bench/run.py" "$exe" "$work/tables" "$work/runs" \
    --backend "$backend" --lock "$lock" --cases "$@"
}
run_bagel_group 0-3 cpu watertz fulvene oxirane
run_bagel_group 0-7 cpu ox dz naphthalene rpsb6
run_bagel_group 20-23 cpu tpe
taskset -c 0-3 python3 -B "$bench/run.py" "$exe" "$work/tables" "$work/cpu4-check" \
  --backend cpu --cases naphthalene rpsb6
for name in naphthalene rpsb6; do
  ln -s "../cpu4-check/$name-cpu" "$work/runs/$name-cpu-4"
done
run_bagel_group 8-11 gpu watertz fulvene oxirane tpe naphthalene rpsb6
run_bagel_group 4-11 gpu ox dz
python3 -B "$bench/audit.py" "$work/runs" "$work/report"
```

启动器的 `--repeat N` 每次追加 N 份 GPU 样本。CPU 参考目录只写一次。审计程序逐一读取形如 `<体系>-cpu-<线程数>` 的复核目录，逐份比较终值并统计中间偏差，每个 GPU 作业的固定输入积分检查只计一次。临时诊断可给[审计程序](audit.py)加 `--cases watertz --repeat 1`，它仍会核查该体系的全部已有样本。完整发布时执行以下命令，在新目录中生成报告。仅当全部体系通过精度和性能检查时，才用同一批数据更新本页表格。

```bash
python3 -B "$bench/audit.py" "$work/runs" "$work/published" --update-readme
```

`results.json` 记录每个作业的配置、输入、程序信息及运行记录、实际残差、各态能量、能隙、选轨来源、分阶段耗时、逐项统计和中间步偏差。`timing.csv` 每行对应一个已核实的进程。`differences.csv` 给出 CPU 值、GPU 值和 GPU 减 CPU 的差。缺测时相应数值留空，失败码保留。审计退出码 0 表示全部通过，1 表示有精度失败、缺失或无效结果，2 表示精度通过但尚未满足性能比较所需的重复次数或运行一致性。
