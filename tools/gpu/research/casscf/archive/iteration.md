# TPE 单卡 CASSCF 迭代

[Oxazole 优化后的回归测试](tpe_regression.md)使用相同的 TPE 输入和计时范围，比较本页版本、Oxazole 优化前版本和当前版本。

单卡 TPE 的热态宏迭代中位数从 **1.382 s 降到 1.280 s**，缩短 **7.3%**。两版每次分别执行 9、8、11 次微迭代，CI Davidson 迭代次数均为 10、8、8。优化后 28 次轨道微迭代和 3 次轨道更新全部在 GPU 上计算。[逐步结果](iteration.json)记录了每次运行的时间、能量、轨道与 CI 残差和逐对象误差。

## 计时

沿用[单体输入](../../../inputs.py)和等权 SA2-CAS(8,8)，基组为 aug-cc-pVDZ，辅助基组为 aug-cc-pVDZ-JKFIT。778 个 AO，2876 个辅助函数，84 个闭壳层、8 个活性、686 个虚轨道。两版都用一张 RTX 3090、一个 MPI 进程、CUDA 12.9、GEMMul8 3.5.7、OpenMP 和 MKL 各 12 线程。两版都设置 `gpu.memory_fraction=0.95`。

用[短程探针](../short_probe.py)记录每轮进入宏迭代到轨道更新完成的 `MACRO_WALL`。第 1 步包含内核选择，首次 CI 积分已在进入循环前准备好。第 2、3 步还包含新轨道上的 CI 积分重建。每次运行取后两步平均作为热态单步耗时，再对四次运行取中位数。原版与开发版交替运行四组。最后为对齐试探向量的累加顺序，另用最终版本重复四次，与同一批原版记录对照。只统计这三个宏迭代，排除 RHF、DF 初始化、首次缓存建立和验证、半正则化与末尾 CI。新增缓存有一次性准备成本，短程结果无法推算收敛总耗时。

| 12 线程，时间中位数 / s | 原 GPU 路径 | 本次 GPU 路径 |
|---|---:|---:|
| 第 1 步 | 1.197 | 1.180 |
| 第 2 步 | 1.255 | 1.171 |
| 第 3 步 | 1.501 | 1.388 |
| 热态单步 | 1.382 | 1.280 |
| 28 次微迭代累计 | 2.338 | 2.294 |

微迭代累计取 `CASOPT_PROF micro`，与宏迭代计时有包含关系。微迭代的主要耗时仍在 DF 响应。前一版已将这个算子移到 GPU，本次整步收益主要来自 Fock 与活性积分变换。

**限制 CPU 线程的独立对照。** 将 OpenMP 与 MKL 各设为 1 线程，各跑一次。两版都做了 9、8、9 次微迭代。热态单步从 3.066 降到 **1.200 s**，缩短 60.8%，约 2.55 倍加速。第三步的微迭代次数与 12 线程不同，只在相同线程设置下比较。主机内存预触碰仍可使用异步工作线程。单线程下首步四指标积分的范数差为 2.48×10⁻¹⁶。6 个态能量最大差 3.23×10⁻¹¹ Eh，`failed=0`。3 个能隙最大差 8.75×10⁻¹² Eh，`failed=2`。两项 `abs_fallback=0`。

## 计算分工

- 闭壳层半变换沿用 RHF 的 INT8 矩阵乘、共享内存和余数重构。CASSCF 保留全部 AO 对，18 个模数分成两组，每组 9 个 warp。按当前设备的共享内存和实际输入检查结果、实测选路。微迭代的 DF 响应沿用 13 个模数。固定同一份 TPE 轨道和白化 DF，预热后 8 次闭壳层 Fock 构造中位数从 192.62 降到 137.99 ms，其中半变换从 142.10 降到 87.69 ms。8 次完整 Fock 矩阵范数差均为零。
- 原始三中心积分在设备缓存中保留一个 AO 三角。此次约 3.64 GB 常驻显存，另约 3.33 GB 保存在锁页主机内存。主机仍有完整的原始 DF 张量。先上传轨道，再异步传输积分，与 Fock 构造重叠。首次在主机上生成参考，逐项核对 17,900,224 个活性半变换元素和 184,064 个第二次变换元素。之后 GPU 负责这两次变换、度量乘、四指标积分、闭壳层能量及自然轨道下的半变换旋转。为兼容其他调用者，主机上仍保留活性半变换副本。
- GPU 计算闭壳层与活性 Fock 的 MO 投影、轨道梯度、主要分母收缩和完整 Hessian 向量积。每步只装载一次 Hessian 所需的固定轨道数据。原生轨道增广 Hessian 使用 cuBLAS 和 cuSOLVER。63,784 维的试探向量、预条件、正交化、子空间本征求解和残差都留在 GPU。主机处理标量控制、打印和停止条件，结束时取回轨道步。轨道指数更新利用反对称生成元的低秩结构，在 184 维子空间求值。步长过大、显存不足或不满足形状条件时保留原有更新。
- 主机仍执行 CI Davidson 求解、RDM 构造、自然轨道小矩阵对角化、部分小矩阵收缩与分母组装。耦合 CI Schur 和信赖域仍使用原有子空间求解器。没有 cuSOLVER 时可以独立使用 GPU Hessian 向量积。另用默认 80% 显存预算复测，TPE 的原始 DF 收缩回退到主机，28 次 GPU 微迭代和 3 次 GPU 轨道更新仍然完成。

## 精度

以改动前的 GPU 程序为参照，12 线程的四次对照得到相同的误差。每组 6 个态能量最大差 2.31×10⁻¹¹ Eh，`failed=0`、`abs_fallback=0`。3 个能隙差依次为 0、9.55×10⁻¹² 和 1.77×10⁻¹¹ Eh，`failed=2`、`abs_fallback=0`。按本次要求单列能隙偏差，未修改项目门限。独立 CPU 与 GPU 的收敛精度没有重新验收。

CPU 的分布式 DF 路径用转置度量矩阵，串行路径用原布局。直接用 cuBLAS 构造活性四指标积分时，首步范数差为 1.87×10⁻¹¹。按对应布局和分块顺序累加后，12 线程下的 4,096 个元素整体范数差为 2.35×10⁻¹⁶，`failed=0`、`abs_fallback=0`。候选不通过时回退到原有实现。

[完整 Hessian 诊断](../checks/check_hessian.py)让原有主机增广 Hessian 求解器产生试探向量。对每个向量分别执行原有的主机轨道投影与完整的 GPU 向量积。两条路径共用同一套 GPU DF 算子和输入，测试覆盖静态 Q、单电子项、旋转块顺序和最终投影。GPU 独立累加两个轨道乘积，再将和送入 13 模数响应。28 个完整向量均通过，`failed=0`、`abs_fallback=4`。最大范数差为 2.04×10⁻¹²，相应向量范数为 4.11。该诊断重复执行响应，未计入性能结果。

[小张量与轨道算法](../checks/check.cc) 70 项和[调度及缓存](../checks/check_schedule.cc) 80 项均为 `failed=0`、`abs_fallback=0`。前者覆盖矩形系数、轨道梯度、已知根的增广 Hessian、秩亏的轨道更新。后者含奇数维的 18 模数半变换。共享内核的 RHF 和 CASSCF 面板测试也通过。独立回放 8 个真实 TPE 试探向量的闭壳层和活性响应，与 GPU 原生 FP64 比较，16 个块最大范数差 2.64×10⁻¹³，`failed=0`、`abs_fallback=1`。

## 复算

按[构建说明](tpe_short.md#复算)为两个版本各链接一个 `probe` 程序。两版需使用相同的 `MACRO_WALL` 计时插桩。此次集群测量复用了静态库，单独重编译变更的 CUDA、MOFile 和 CASSecond 翻译单元。集群工作区 `cas-iter` 中保留了对照程序、输入与日志。在有 `cas8.bgcsf` 的目录执行以下命令，令 `repo`、`before`、`after` 分别指向仓库根目录与两个程序的绝对路径。当前版本的计时程序是 `cas-iter/ah10`，参照为 `cas-iter/before-iter`。参照日志名中的 `ah8` 标识当时的交替测试批次。

```bash
set -e
python3 -B "$repo/tools/gpu/inputs.py" .
export CUDA_VISIBLE_DEVICES=0 I_MPI_FABRICS=shm OMP_STACKSIZE=256M
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OMP_PLACES=cores OMP_PROC_BIND=close
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
for r in 1 2 3 4; do
  order=(before after)
  if ((r % 2 == 0)); then order=(after before); fi
  for mode in "${order[@]}"; do
    "${!mode}" tpe1-casscf-iter.json >"$mode-$r.log" 2>&1
  done
done
python3 -B "$repo/tools/gpu/research/casscf/iteration.py" \
  --before before-{1..4}.log --after after-{1..4}.log
```

[计时脚本](../iteration.py)检查逐步能量、宏迭代计时、CI 残差和迭代次数。微迭代次数或 CI 工作量不同的两组会被拒绝。独立 Fock 验证使用 [replay.py](../checks/replay.py) 生成的程序，在含有相同 `trial.bin` 和首步 `macro0.bin` 的目录依次执行 `./before-replay trial.bin fock-reference macro0.bin` 和 `./after-replay trial.bin fock-test macro0.bin`。两者共用 `fock.bin`。

用 `bash tools/gpu/research/build.sh "$build" "$work/hvp" hvp` 链接独立 Hessian 诊断程序，运行 `"$work/hvp/hvp" tpe1-casscf-iter.json >hvp.log 2>&1`，最后用 `python3 -B "$repo/tools/gpu/research/casscf/checks/check_hessian.py" --verify hvp.log` 核对数量和容差。
