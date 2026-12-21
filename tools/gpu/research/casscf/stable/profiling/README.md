# 单卡 CASSCF 剖析与 CI 优化

[轨道外推与固定算子优化](orbital-20261221/README.md)给出新一轮完整收敛的八例对照，包括四苯乙烯。下文的短程计时保留作历史记录。

[下一轮显存复用、核融合与预条件实测](residency/README.md)沿用本页优化后的程序作性能对照。

[DF 半变换调度核验](half/README.md)记录固定迭代算法后，直接计算与读取缓存的选路、算子检查及同一输入下的 CPU/GPU 结果。

2026 年 12 月 21 日，在 Xeon Silver 4310 和单张 RTX 3090 上复测。[八例基准](../README.md)是唯一的体系表。本轮只比较相同参数下的两版 GPU 程序，分别对照同一批 CPU 结果。所有完整计算保持基准输入、初猜、后端精度和收敛条件。GPU 作业通过文件锁串行运行，计时剔除排队时间。当前数据只验证了一种 GPU。

## 不挂分析器的三次复测

- **反式二苯乙烯**的 CASSCF 中位耗时从 15.66 秒降至 9.11 秒（1.72 倍），总耗时从 18.22 秒降至 11.79 秒。每次的 61 个宏步、529 个微步保持一致。33 次从头回退改为 33 次设备端重启，Davidson 作用向量数从 9,319 降至 6,130。对照组有一次旋转使用 cuBLAS，其他样本均使用融合内核。
- **11-顺式 RPSB6** 的 CASSCF 中位耗时从 46.08 秒降至 34.54 秒（1.33 倍），总耗时从 57.76 秒降至 45.99 秒。宏步均为 32，微步从 288 减到 287。8 次从头回退改为 8 次设备端重启，作用向量数从 1,964 降至 1,507。CI 与 RDM 合计从 28.383 秒降至 16.841 秒。
- **萘**的 CASSCF 中位耗时从 2.83 秒降至 2.56 秒（1.11 倍），总耗时从 8.28 秒降至 7.87 秒。5 个宏步、26 个微步保持一致。2 次从头回退改为 2 次设备端重启，作用向量数从 443 降至 330。

[逐次计时与 CI 计数](ci.json)取自独立进程，不挂分析器。每版每个重点体系各运行三次，取各阶段中位数。反式二苯乙烯使用 8 个主机线程，萘和 RPSB6 使用 4 个。每例检查输入模板、CSF 表内容、设备、主机亲和性、线程配置、CPU 参考日志和完整收敛记录。系统负载和运行时选路仍可能引入波动。

`same_outer_work` 比较 RHF、宏步、微步和拒绝步数，`same_ci_work` 比较求解次数、CI 迭代量、Hamiltonian 作用向量数、稠密求解和回退次数。`same_solver` 还检查 Gram 和旋转内核的选择。`elapsed_ratios` 为对照组耗时除以优化组耗时，包含算法减少的工作量。

## 热点与实现

- **Davidson 子空间。** 对照程序在子空间已满时从原始初猜重新求解。现在保留全部 Ritz 向量和待加入的修正向量，在设备端重新正交化，并重新计算 Hamiltonian 作用和投影矩阵。[重启条件](../../../../../../src/multi/casscf/cuda/ci/plan.h)由列数、QR 容量、归约缓冲区和试算精度决定。无法安全重启时仍可回退，两条路径共用一次 CI 迭代预算。最终独立残差复核保留。
- **隐式 CSF 对角元。** 每行缓存一个字节，标记是否有不同连接重复指向同一非自身目标。首轮按连接结构分类，后续积分改变时只跳过确定无贡献的交叉项，仍计算全部自连接项。[独立检查](../../checks/README.md#隐式-csf-对角元检查)先将双电子积分置零再改变两次。三次完整向量的范数误差上限为 3.44×10⁻¹⁴，失败与仅靠绝对容差通过的次数均为零。
- **设备校准。** 以三组各 64 次空内核启动的平均延迟取中位数。TPE 剖析的一组三次测量为 6.98、7.02、54.73 μs，调度器取 7.02 μs。该改动降低了单次尖峰对选路的影响。生产代码没有按分子、基组、显卡型号或实测耗时指定求解器。

[Nsight Systems 内核统计](kernels.json)包含从 RHF 开始的整段记录。内核时间可能重叠，不能当作 CASSCF 墙钟时间。反式二苯乙烯和 RPSB6 的优化版跟踪采自上述前两项改动之后，TPE 还包含启动延迟校准。跟踪均早于最后的迭代预算保护与重启计数补丁，性能比较用的 `final` 包含全部改动。

- 反式二苯乙烯的内核启动次数由 395,347 降到 109,024，`sytrd4_cta` 系列的累计时间由 2.811 秒降到 0.117 秒。
- RPSB6 的 `ci_sigma::diagonal` 均调用 32 次，累计时间由 6.877 秒降到 0.757 秒。单独验证该改动时，保留设备端重启的两次运行中，32 个宏步的逐态能量输出逐字相同。一次 CASSCF 计时分别为 40.72 和 34.39 秒。
- RPSB6 优化后的最大单项内核为 FP64 NN 矩阵乘，累计 10.725 秒。环氧乙烷的对照跟踪中，FP64 TN 矩阵乘单项占 5.372 秒，全部内核累计 11.107 秒。后续应先按调用位置和矩阵形状拆分这些耗时。

## 数值回归

[各步耗时与终值](acceptance/timing.csv) · [逐项 CPU/GPU 误差](acceptance/differences.csv) · [残差、张量和中间轨迹](acceptance/results.json)

优化版的七个体系共 13 次完整计算。正式检查覆盖 16 项 RHF、61 项态能量、101 项两两能隙和 13 个完整积分张量。各类 `failed`、`missing` 和 `abs_fallback` 均为零。RHF、态能量和能隙的最大绝对误差分别为 6.594×10⁻¹⁰、7.269×10⁻¹⁰、4.758×10⁻¹¹ Hartree，均低于 10⁻⁹ Hartree。

水、富烯、噁唑和环氧乙烷各完整运行一次，用于数值回归。反式二苯乙烯测了三次，低于正式发布计划的五次。萘以 4 线程 CPU 为准，8 线程只记录诊断。RPSB6 的两份参考均参与验收，与 4、8 线程 CPU 的最大态能量误差分别为 4.127×10⁻¹¹ 和 7.269×10⁻¹⁰ Hartree。

萘对 4 线程参考的 RHF、态能量、能隙最大绝对误差依次为 6.821×10⁻¹³、1.330×10⁻¹⁰、2.916×10⁻¹¹ Hartree。对 8 线程参考分别为 4.251×10⁻⁹、4.032×10⁻⁹、1.847×10⁻¹¹ Hartree，三次测量共 3 项 RHF 和 9 项态能量超过 10⁻⁹ Hartree，能隙均通过。

环氧乙烷的 CPU 和 GPU 分别用了 137 和 146 个宏步，均无拒绝步。136 个共同未收敛步中，态能量和能隙分别有 63、104 步超过提示线。第 88 步最大能隙差为 0.006514 Hartree。两端在第 86、95 步分别出现相近的能量变化，轨迹进度存在偏移。能量有序，最小态间隔均大于 0.0126 Hartree，最终能隙差小于 3×10⁻¹² Hartree。未做跨后端波函数重叠分析，能量排序本身无法确认态身份。

另用生产版 `BAGEL` 跑通反式二苯乙烯，CASSCF 用时 9.05 秒，16 项能量检查和完整积分张量检查均通过。独立负例只将 `maxiter_fci` 改为 1，程序按预期报 CI 未收敛，未输出收敛能量。负例不参与计时或数值回归。

## 四苯乙烯只测前三个宏步

[两份短程跟踪](tpe.json)只将模板的 `casscf.maxiter` 改为 3。RHF 均为 27 步，随后记录第 0、1、2 步，两次均出现 26 行微迭代残差。对照组每步耗时为 1.331、1.466、1.519 秒，优化组为 1.318、1.478、1.536 秒。合计 4.316 和 4.333 秒，单次剖析没有显示提速。

两版 GPU 的态能量最大偏差为 1.299×10⁻¹⁰ Hartree，超过中间提示线的步数为零。能隙最大偏差为 2.194×10⁻¹¹ Hartree，第 1、2 步超过提示线。两次作业均因指定宏步上限退出，不计入最终能量或全流程性能验收。

## 复核与复跑

集群原始日志位于 `$BAGEL_WORK/cas-prof-hA2gqr`。对照和优化目录分别是 `control/runs` 和 `final/runs`，生产程序为 `final/BAGEL`，诊断程序为 `final/probe`。原始 CPU 参考和 CSF 表均来自 `bench8-CQjGmW`。运行以下命令可在新目录重新检查结果。

```bash
root=$BAGEL_WORK
bench="$root/source/tools/gpu/research/casscf/stable"
profile="$root/cas-prof-hA2gqr"
out=$(mktemp -d)
cd "$profile"
python3 -B "$bench/profile_ci.py" compare control/runs final/runs "$out/ci.json" \
  --cases dz naphthalene rpsb6 --repeat 3
python3 -B "$bench/profile_ci.py" tpe-check tpe-trace tpe-final-trace "$out/tpe.json"
python3 -B "$bench/profile_ci.py" kernels rpsb6-new-trace/profile.sqlite "$out/kernel.json" \
  --match ci_sigma::diagonal
python3 -B "$bench/audit.py" final/runs "$out/acceptance" --repeat 1 \
  --cases watertz fulvene ox oxirane dz naphthalene rpsb6
```

最后一条命令按基准计划检查重复次数。本轮有单次回归样本，因此精度通过时预期返回 2。返回 1 表示精度或完整性检查失败。

重新测量时按[构建说明](../README.md#在集群复跑)分别编译两版程序，各用新的结果目录并链接同一批 CPU 参考。下面的示例从仓库根目录执行，`build` 指向对应的 CUDA 构建目录。两次测量共用同一份 CSF 表和锁。

```bash
work="$root/bench8-CQjGmW"
trial=$(mktemp -d "$root/ci.XXXXXXXX")
lock="$root/.gpu0.lock"
bash tools/gpu/research/build.sh "$build" "$trial/diag" probe
mkdir "$trial/runs"
for ref in "$work"/runs/{dz,naphthalene,rpsb6}-cpu*; do
  ln -s "$ref" "$trial/runs/"
done
taskset -c 4-11 python3 -B "$bench/run.py" "$trial/diag/probe" "$work/tables" "$trial/runs" \
  --backend gpu --lock "$lock" --repeat 3 --cases dz
taskset -c 8-11 python3 -B "$bench/run.py" "$trial/diag/probe" "$work/tables" "$trial/runs" \
  --backend gpu --lock "$lock" --repeat 3 --cases naphthalene rpsb6
mkdir "$trial/tpe"
cd "$trial/tpe"
python3 -B "$bench/profile_ci.py" tpe-input "$work/tables" input.json
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 I_MPI_PIN=0
flock "$lock" taskset -c 8-11 nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --export=sqlite -o profile "$trial/diag/probe" input.json >profile.log 2>&1
```

保留每次的输入、初猜诊断、日志和 SQLite 文件。用 `tpe-check` 成对复核短程结果。它检查输入、单卡设备、RHF 与 CI 残差、三个宏步及唯一预期的宏步上限异常。
