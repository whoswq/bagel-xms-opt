# 四苯乙烯的原始 CPU 与单卡 SC-NEVPT2 对照

**本次 TPE 基态 SC-NEVPT2 例外通过。** 2026-12-21 经人工复核，接受本次独立收敛对照的偏差。自动审计保留原判定，后续复测仍按[项目门限](../../../../docs/gpu/VALIDATION.md)执行。

固定同一份 CPU 参考波函数后，四线程原始 CPU 与单卡计算基态微扰分别用时 **738.025 和 28.617 秒**，加速 25.79 倍，八个分项和总能量均通过。两端从分子输入各自收敛时，融合单卡的微扰仅需 3.425 秒，但总能量差为 **1.602×10⁻⁹ Eh，超出 1×10⁻⁹ Eh 门限**。[逐项结果](results/tpe_cpu.json)包含超限记录。

## 耗时

[四苯乙烯输入](../casscf/stable/inputs/tpe.json)采用 aug-cc-pVDZ 和 aug-cc-pVDZ-JKFIT。三态平均 CAS(10,10) 收敛后只对根 0 计算强收缩微扰。冻结 26 个核轨道，参与相关计算的闭壳层轨道为 57 个，虚轨道为 685 个，辅助函数为 2876 个。Xeon Silver 4310，单张 RTX 3090，MKL 与 OpenMP 均用 4 线程。两次从 CPU 归档重启的进程依次绑定逻辑核 0–3。融合单卡复用[此前同一版程序的整程样本](results/fusion/tpe.json)，主机端绑定核 4–7。每条路径各测一次，未挂分析器。

| 阶段（秒） | 原始 CPU，CPU 归档 | 单卡，CPU 归档 | 单卡，GPU 归档 | 单卡，直接交接 |
|---|---:|---:|---:|---:|
| 载入参考态及重建积分 | 12.37 | 12.35 | 12.18 | 无需重启 |
| 密度矩阵 | 9.095 | 0.444 | 0.450 | 0.153 |
| Fock 与半正则化 | 18.114 | 15.745 | 15.839 | 1.053 |
| DF 变换 | 10.569 | 10.380 | 10.563 | 0.510 |
| 活性矩阵 | 51.366 | 0.246 | 0.246 | 0.284 |
| 八项能量合计 | 648.880 | 1.802 | 1.806 | 1.425 |
| **微扰合计** | **738.025** | **28.617** | **28.903** | **3.425** |
| 重启进程墙钟时间 | 751.759 | 42.471 | 42.602 | — |

微扰合计取 `NEVPT2_RESULT seconds`，排除载入归档。原始 CPU 把八项一起计时，单卡将 `external` 与 `primed` 相加。八项占原始 CPU 微扰时间的 87.9%。在 CPU 归档上，单卡微扰的 Fock 和 DF 变换合计 26.12 秒，占 91.3%。直接交接保留设备上的 DF，这两项合计降至 1.56 秒。两次重启的外部收缩均有 212 次 Ozaki II，Gram 的 8 次乘积均选用 FP64。直接交接时 Gram 选用 7 次 Ozaki II、1 次 FP64。

从分子输入开始，CPU 与融合单卡的 RHF 分别用时 656.30、12.98 秒，CASSCF 为 8437.84、331.47 秒。加上分子准备、自动选轨和微扰，五个阶段分别合计 9849.22、348.28 秒。CPU 分两次运行，未记录准备进程的独立墙钟时间，阶段和不含归档读写及进程启动。融合单卡实测整程墙钟为 348.80 秒。原始 CPU 与融合单卡的微扰时间比为 215.45，五阶段时间比为 28.28。这两个比值均来自单次测量。

## 能量及收敛

| 对照 | 参考能绝对差（Eh） | 相关能绝对差（Eh） | 总能量绝对差（Eh） | 八项最大绝对差（Eh） | 超限项数 |
|---|---:|---:|---:|---:|---:|
| 固定 CPU 归档，更换微扰实现 | 0 | 6.79e−14 | 1.14e−13 | 2.04e−13 | 0 |
| 固定单卡微扰，更换归档 | 4.64e−10 | 2.04e−9 | 1.58e−9 | 1.56e−9 | 3 |
| GPU 归档重启与融合单卡 | 0 | 2.39e−11 | 2.39e−11 | 1.12e−11 | 0 |
| 原始 CPU 与独立融合单卡 | 4.64e−10 | 2.07e−9 | 1.60e−9 | 1.57e−9 | 3 |

各组分别检查 1 项参考能、1 项相关能、1 项总能量和 8 个分项，`abs_fallback` 均为零。两组超限均发生在相关能、总能量和 `(-1)` 分项。只更换归档就重现了大部分偏差。两次 GPU CASSCF 的三态能量打印到 17 位有效数字均相同，尚未逐项比较轨道和 CI 向量。若后续复测仍超限，可比较两份归档的活性子空间、各态密度和半正则轨道，再追踪 `(-1)` 分项的范数与分母。

两端 RHF 均为 27 步，能量差 4.18×10⁻¹¹ Eh。CASSCF 均为 175 个宏步，CPU 和 GPU 分别有 2448 和 2456 个微步。最后的梯度分别为 9.40×10⁻¹¹ 和 9.52×10⁻¹¹，均小于 1×10⁻¹⁰。逐次 CI 检查通过。三态 CASSCF 能量和三组能隙的最大差分别为 6.43×10⁻¹⁰ 和 2.63×10⁻¹⁰ Eh，均通过。未收敛步的日志精度不足以检查逐步偏差。微扰只算了基态，未检查微扰能隙。

## 复现

使用[八例配置](FUSION.md)的单卡构建、CPU 构建和 CSF 表。在 `BAGEL_WORK` 下，本次实验目录为 `scratch/nevpt2.urqrE7hJ`。其中 `cases/tpe` 的归档由 `builds/cpu/src/BAGEL`（相对 `BAGEL_WORK`）生成。两次重启的输入、日志和进程记录位于 `tpe-cpu.2Glua71l/tpe`，分别运行 `cpu_fused` 和 `cuda_tuned`。GPU 归档来自 `ready/tpe`，其重启记录位于 `tpe-cpu.2Glua71l/gpu/tpe`。融合对照复用 `tuned/auto/tpe/run0.log`。不同阶段使用独立构建，机器上还有其他作业。

在仓库根目录执行以下命令。将 `prep`、`cpu`、`cuda` 设为三个可执行文件，`tables` 指向 CSF 表。用与 CPU 构建一致的头文件路径和链接选项编译[归档读取程序](checks/archive_roots.cc)。下例假设使用 MPI 和 MKL，`build` 为 CPU 构建目录，Boost 和 MKL 路径已加载。

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export OMP_STACKSIZE=1G OMP_MAX_ACTIVE_LEVELS=2 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0
export CUDA_VISIBLE_DEVICES=0 I_MPI_FABRICS=shm I_MPI_PIN=0
bench=tools/gpu/research/nevpt2
lock="$BAGEL_WORK/.gpu0.lock"
w=$(mktemp -d "$BAGEL_WORK/scratch/nevpt2-restart.XXXXXXXX")
mpicxx -DHAVE_CONFIG_H -DNDEBUG -fopenmp -I. -I"$build" "$bench/checks/archive_roots.cc" \
  -L"$build/src/.libs" -Wl,-rpath,"$build/src/.libs" -lbagel \
  -lmkl_intel_lp64 -lmkl_intel_thread -lmkl_core -liomp5 -lpthread -lm \
  -lboost_regex -lboost_serialization -o "$w/archive_roots"
run=(taskset -c 0-3 python3 -B "$bench/bench.py" --work "$w" --tables "$tables" --cases tpe --states 0)
"${run[@]}" --prepare "$prep"
export OMP_PLACES=cores OMP_PROC_BIND=close MKL_DYNAMIC=FALSE OMP_DYNAMIC=FALSE
"${run[@]}" --run "$cpu" --backends reference
flock "$lock" taskset -c 0-3 python3 -B "$bench/checks/restart.py" "$w/tpe" --run "$cuda"
taskset -c 0-3 "$w/archive_roots" "$w/tpe/ref" > "$w/roots.log"
flock "$lock" taskset -c 4-7 python3 -B "$bench/pipeline.py" --work "$w" --tables "$tables" \
  --cases tpe --mode auto --run "$cuda"
flock "$lock" taskset -c 4-7 python3 -B "$bench/bench.py" --work "$w/gpu" --tables "$tables" \
  --cases tpe --gpu-reference --prepare "$cuda"
flock "$lock" taskset -c 0-3 python3 -B "$bench/checks/restart.py" "$w/gpu/tpe" --run "$cuda" --gpu-reference
python3 -B "$bench/checks/restart.py" "$w/tpe" --audit "$w" --roots "$w/roots.log" \
  --control "$w/gpu/tpe" --output "$w/tpe_cpu.json"
```

本次审计因两组比较共 6 项超限返回 1。若新算的 GPU 归档三态能量与融合样本不完全一致，可去掉 `--control` 及其参数，单独复核主对照。已有归档时可将 `prepare.json`、`prepare.log`、`ref.archive` 和 `cas10-10.bgcsf` 链接到新目录的 `tpe/` 下，跳过准备阶段。复核本次记录时将 `--audit` 指向原实验的 `tuned` 目录，输出须使用新文件名。
