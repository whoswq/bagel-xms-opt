# 从 RHF 到 SC-NEVPT2 的单卡计时

2026-12-21 在[项目八例](../casscf/stable/inputs/)上，分别启动旧版和新版，从分子输入开始算到基态微扰结束。两版均在同一进程依次完成 DF-RHF、自动选轨、SA-CASSCF 和逐态 SC-NEVPT2。两版都开启原有 CUDA 外部收缩和 GPU Gram，均未读写参考态归档。旧版需要把 DF 积分送回主机。新版使用[设备交接、联合收缩及自适应 Ozaki II](../../../../docs/gpu/nevpt2/README.md)。

## 整程与微扰用时

单位为秒。微扰取 `NEVPT2_RESULT seconds`，包括态专属 Fock、轨道半正则化、积分变换、密度和八项能量。整程取独立进程启动到退出的墙钟时间，包含程序初始化和输出，排除等锁时间。每种实现各测七例 3 次、四苯乙烯 1 次。表中按体系、版本和指标分别取中位数。末行是中位数之和，较慢的体系权重更大。

| 体系 | CAS | 旧微扰 | 新微扰 | 微扰倍数 | 旧整程 | 新整程 | 整程倍数 |
|---|---|---:|---:|---:|---:|---:|---:|
| 富烯 | (6,6) | 0.254 | 0.082 | 3.08× | 1.706 | 1.362 | 1.25× |
| 环氧乙烷 | (6,7) | 0.522 | 0.170 | 3.06× | 9.490 | 8.565 | 1.11× |
| 水 | (8,8) | 0.289 | 0.132 | 2.19× | 1.517 | 1.328 | 1.14× |
| 噁唑 | (12,10) | 1.930 | 0.504 | 3.83× | 4.744 | 3.287 | 1.44× |
| 反式二苯乙烯 | (10,10) | 4.162 | 0.808 | 5.15× | 15.704 | 11.547 | 1.36× |
| 萘 | (10,10) | 9.305 | 1.398 | 6.65× | 17.632 | 7.157 | 2.46× |
| RPSB6 | (12,12) | 46.366 | 3.982 | 11.64× | 83.164 | 37.206 | 2.24× |
| 四苯乙烯 | (10,10) | 48.940 | 3.425 | 14.29× | 387.578 | 348.801 | 1.11× |
| 合计 | | 111.768 | 10.503 | 10.64× | 521.534 | 419.254 | 1.24× |

[富烯、噁唑和反式二苯乙烯](results/fusion/tuned_mid.json)、[水、环氧乙烷、萘和 RPSB6](results/fusion/repeated.json)、[四苯乙烯](results/fusion/tpe.json)保留了所有独立样本。四苯乙烯新版 CASSCF 单步任务耗时 331.47 秒，占整程约 95%。其他任务也在使用主机。样本数有限，尤其四苯乙烯只有一次观测，不据此推断跨平台性能。

### 参考态文件与设备搬运

[另一次实测](results/fusion/first_split.json)把旧版拆成准备和重启两个进程，明确执行 `save_ref` 和 `load_ref`。各测 3 次，逐次相加后取中位数。富烯为 2.273 秒，归档 531,459 字节。噁唑为 5.432 秒，归档 4,797,719 字节。相应的旧版单进程分别为 1.706 和 4.744 秒。差值包含第二次启动和 CUDA 初始化，不能全部归入磁盘 I/O。两进程结果也与旧版单进程能量逐项相符。

新版八例均记录 `store=device host_ao=0 vi_download=0`。四苯乙烯旧版的 `CUDA_DF_EXPORT` 记录 13,926,374,272 字节。新版直接复用 6,972,137,248 字节的三角 DF，变换后保留 1,664,720,832 字节的响应缓冲供微扰使用。仍要回传活性相关块和带撇扇区的压缩乘积。以上各数对应不同数组，不可相减作为 PCIe 总流量。

RPSB6 旧版 Gram 按传入的双激发列、单激发列和两套权重计算，上传量为 `8 × [226512 × (10440 + 144) + 2 × 144²] = 19,179,555,840` 字节。新版上传稀疏算符和单激发向量，在设备上生成双激发行，计数为 924,774,584 字节，减少约 95.2%。首样本的 Gram 时间由 23.72 降至 1.28 秒，对应设备缓冲从 240,028,416 增至 1,957,166,520 字节。这项加速以更多显存换取更少传输。没有测量全进程峰值。

## 收益来自哪些计算

以下拆分使用两例首次运行的原始时间。Gram 用时已计入密度。外部列仅含五个无撇扇区，另三项单列。

| 体系和实现 | Fock | DF | 密度 | 活性 | 外部五项 | 带撇三项 |
|---|---:|---:|---:|---:|---:|---:|
| RPSB6 旧 | 8.161 | 4.652 | 24.022 | 5.870 | 3.271 | 0.433 |
| RPSB6 新 | 0.427 | 0.260 | 1.610 | 1.259 | 0.360 | 0.233 |
| 四苯乙烯旧 | 21.803 | 12.006 | 0.517 | 1.168 | 12.789 | 0.657 |
| 四苯乙烯新 | 1.053 | 0.510 | 0.153 | 0.284 | 1.161 | 0.264 |

- **设备端变换。** 直接交接白化 DF，用所选根的密度重建 Fock。复用半变换，并从活性三指标因子计算交换修正，省掉一次 AO 交换构造。旧版、新版都保留原有 Dyall 分母和范数判据。
- **矩阵乘与融合。** 对[关闭微扰 Ozaki II 的同一构建](results/fusion/off.json)和开启 `auto` 的首次运行各测一次。噁唑 0.556 → 0.519 秒，反式二苯乙烯 1.022 → 0.808 秒，RPSB6 10.506 → 4.149 秒。两端均复用 DF，保留 CASSCF 的 Ozaki II。此开关还影响外部分块与正负二阶扇区的打包、二次型和归约融合，差值包含这些变化。RPSB6 的主 Gram 采用 84 次 Ozaki II 和 1 次 FP64，外部采用 68 次 Ozaki II。水和环氧乙烷首样本两处均未采用 Ozaki II。计数不涉及 CASSCF、细长加权乘积和 CPU 上的带撇收缩。
- **微扰图。** [联合生成三阶、四阶修正](../../../sequant_pass/nevpt2/README.md)后，12 轨道双投影修正从 3,383,368,704 减为 2,532,363,264 次乘加，仍需构造 Gram。首版已有这一化简和设备交接。[首版三例](results/fusion/first_mid.json)和[其余五例](results/fusion/first_others.json)保留中间结果。最终版还增加了交换项消除、CPU 独立循环并行和目标机探测参数。两次运行的差值不能解释为探测参数的独立收益。
- **CPU。** 对同一 CPU 归档单独执行 `projected`，用 4 线程绑定逻辑核 8–11，两版各测 3 次。富烯微扰中位数由 0.380 降至 0.339 秒，活性部分由 0.040 降至 0.019 秒。噁唑由 4.603 降至 2.588 秒，活性部分由 2.347 降至 0.664 秒。[改前](results/fusion/cpu23.json)和[改后](results/fusion/cpu_fused.json)均与原始 CPU 逐项对照，未使用 `verify` 计时。独立的合成张量实验另有[默认](results/fusion/graph_auto.json)和[指定参数](results/fusion/graph_tuned.json)两组记录。

## 精度与收敛

[汇总审计](results/fusion/summary.json)以 10⁻⁹ Eh 逐项判定终值。旧版单卡栏把每例的首个旧版样本与其他所有样本比较，含旧版自身的重复。CPU 栏只检查新版，使用[独立收敛的 CPU 态能量](../casscf/stable/profiling/orbital-20261221/acceptance/differences.csv)和[归档微扰参考](README.md)。RPSB6 同时对照 4 和 8 线程 CASSCF，萘按项目约定使用 4 线程。两两能隙由各自未舍入的态能量重算。

| 对照 | 物理量 | 项数 | 最大绝对差（Eh） | failed | abs_fallback |
|---|---|---:|---:|---:|---:|
| 旧版单卡 | RHF | 36 | 0 | 0 | 0 |
| 旧版单卡 | CASSCF 态能量 | 153 | 1.58e-10 | 0 | 0 |
| 旧版单卡 | CASSCF 能隙 | 303 | 1.6e-11 | 0 | 0 |
| 旧版单卡 | 微扰相关能 | 36 | 2.57e-11 | 0 | 0 |
| 旧版单卡 | 微扰总能量 | 36 | 1.36e-10 | 0 | 0 |
| 旧版单卡 | 八项分量 | 288 | 2.92e-11 | 0 | 0 |
| CPU 验收参考 | RHF | 25 | 6.59e-10 | 0 | 0 |
| CPU 验收参考 | CASSCF 态能量 | 102 | 7.28e-10 | 0 | 0 |
| CPU 验收参考 | CASSCF 能隙 | 192 | 2.63e-10 | 0 | 0 |
| 七例原始 CPU | 微扰输入参考能 | 21 | 9.56e-11 | 0 | 0 |
| 七例原始 CPU | 微扰相关能 | 21 | 1.07e-11 | 0 | 0 |
| 七例原始 CPU | 微扰总能量 | 21 | 9.69e-11 | 0 | 0 |
| 七例原始 CPU | 八项分量 | 168 | 2.99e-11 | 0 | 0 |

八例均只对根 0 加微扰，未检验微扰激发能。上表生成时，四苯乙烯另有 GPU CASSCF 归档上的 CPU 投影对照，总能量差 2.38×10⁻¹¹ Eh。后续[四苯乙烯原始 CPU 对照](TPE.md)单列。同一 CPU 归档上总能量差 1.14×10⁻¹³ Eh。独立收敛后融合单卡与原始 CPU 的总能量差 1.60×10⁻⁹ Eh，相关能、总能量和 `(-1)` 分项超限。本次四苯乙烯基态结果例外通过。萘的[历史 8 线程诊断参考](../casscf/stable/profiling/orbital-20261221/README.md)与本轮结果在 RHF 已相差 4.25×10⁻⁹ Eh，3 项 RHF 和 9 项 CASSCF 态能量超限，9 项能隙通过。该组单列在 `vs_scf_cpu.diagnostic`。

两版均核对 RHF 和二阶优化收敛标记、每次 CI 的残差和迭代上限。最大 RHF 残差为 8.22×10⁻¹² 以内，最后一次 CI 的最大 RMS 为 4.99×10⁻¹² 以内。环氧乙烷的宏迭代与微迭代从 152 和 1497 变为 146 和 1472，整程变化含迭代数差异。其余体系两版步数相同，四苯乙烯均为 175 和 2456。生产日志的逐步能量只有 8 位小数，无法按项目门限计算未收敛步骤的超限次数，未把此项计为通过。逐态 SC-NEVPT2 没有振幅迭代。

22 次新版计算的活性积分首块检查全部通过。外部和主 Gram 分别采用 575 和 316 次 Ozaki II，另有 33 和 22 次原生 FP64。78 次形状试算没有数值拒绝或仅靠绝对门限通过的情况。未链接 GEMMul8 的独立 CUDA 外部和 Gram 测试也通过，日志见实验目录中的 `fusion/native_external.log` 和 `fusion/native_gram.log`。

[同一参考态的 CPU 对照](results/fusion/checks_cpu.json)和[GPU 对照](results/fusion/checks_gpu.json)均在内存中追加原始 CPU 求解。富烯取根 1、关闭冻结核，水取根 0、开启冻结核，两例均冻结 3 个虚轨道。最大总能量差 7.11×10⁻¹³ Eh，最大分项差 4.45×10⁻¹³ Eh。16 次完整张量检查包括 3-RDM、双空穴密度、A3 和 A3t，最大 Frobenius 偏差 4.58×10⁻¹³，全部通过，绝对门限补充通过数为零。这些检查会重建四阶密度，未纳入计时。

[行列式水分子](results/fusion/smoke.txt)共 10 次，覆盖 CPU 构建收到 CUDA 请求的回退、冻结空间和范数阈值。[独立外部核](results/fusion/test_external.txt)覆盖常驻、流式、尾块、零闭壳层和大于 256 的活性轨道对数，最大能量差 7.96×10⁻¹³。[独立 Gram 核](results/fusion/test_gram.txt)覆盖稀疏行生成、多块累加及工作区受限，最大 Frobenius 偏差 1.93×10⁻¹⁴。

## 复现

基于 `3a54972` 加本次工作树改动，Xeon Silver 4310，单张 RTX 3090，CUDA 12.9，驱动 535.309.01，MKL、OpenMP 和 GEMMul8。用[构建流程](../../../../docs/gpu/DEVELOPMENT.md)及[目标机探测程序](../../../sequant_pass/nevpt2/README.md)重新编译受影响的对象。CPU 探测得到 L2 为 1,310,720 字节，DGEMM 开销折合 1,323 次乘加。GPU 探测得到每块 256 线程、启动开销折合 479,129 次乘加、L2 为 6,291,456 字节、82 个 SM、24,259 MiB 显存。目标机不同应重新探测或用默认构建。运行时仍核对显存预算、矩阵形状和首块精度、速度。

实验目录相对 `BAGEL_WORK` 为 `scratch/nevpt2.urqrE7hJ`。单卡基线、首版和最终版依次为 `cuda234`、`cuda_fused`、`cuda_tuned` 下的 `src/BAGEL`。基线已含上一版 SC-NEVPT2 优化，不能用仓库基准提交直接替代。CPU 两版为 `cpu23` 和 `cpu_fused`。原始运行在 `fusion`、`tuned`、`recheck` 中，后两者复用已有基线或首次样本。补测四例的顺序为新、旧、旧、新。

下面从仓库根目录运行，先将 `base`、`cuda`、`cpu` 设为上述基线、最终单卡及 CPU 可执行文件，将 `tables` 指向[匹配的 CSF 表](../casscf/stable/README.md)。使用全新目录。若要追加样本，运行时用 `--start` 指定起始编号，审计时用 `--repeat` 读入全部样本。

```bash
export CUDA_VISIBLE_DEVICES=0 I_MPI_FABRICS=shm I_MPI_PIN=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export OMP_STACKSIZE=1G OMP_MAX_ACTIVE_LEVELS=2 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0
bench=tools/gpu/research/nevpt2
lock="$BAGEL_WORK/.gpu0.lock"
w=$(mktemp -d "$BAGEL_WORK/scratch/nevpt2-pair.XXXXXXXX")
for group in mid four tpe; do
  case "$group" in
    mid) opts=(--cases fulvene ox dz --repeat 3) ;;
    four) opts=(--cases watertz oxirane naphthalene rpsb6 --repeat 3) ;;
    tpe) opts=(--cases tpe) ;;
  esac
  run=(python3 -B "$bench/pipeline.py" --work "$w" --tables "$tables" "${opts[@]}")
  flock "$lock" taskset -c 4-7 "${run[@]}" --mode base --run "$base"
  flock "$lock" taskset -c 4-7 "${run[@]}" --mode auto --run "$cuda"
  "${run[@]}" --mode auto --audit "$w/$group.json"
done
python3 -B "$bench/checks/summary.py" "$w"/{mid,four,tpe}.json --output "$w/summary.json"
flock "$lock" taskset -c 4-7 python3 -B "$bench/checks/split.py" "$base" \
  --work "$w" --tables "$tables" --cases fulvene ox --repeat 3
python3 -B "$bench/checks/handoff.py" "$cpu" --work "$w/cpu" --tables "$tables"
flock "$lock" python3 -B "$bench/checks/handoff.py" "$cuda" --work "$w/gpu" --tables "$tables" --cuda
```

对照 `off` 使用同一 `pipeline.py`、最终单卡构建及 `--mode off --cases ox dz rpsb6`，运行和审计均取一次。CPU 计时按[归档流程](README.md)在两份工作目录复用同一准备日志、归档及原始 CPU 结果，使用 `--cases fulvene ox --states 0 --repeat 3 --backends projected`。独立 GPU 测试按同页命令编译。要覆盖 Tensor Core 分支，使用 C++20，加入 `-DBAGEL_GEMMUL8`、相应的头文件目录、静态库和 `-lcublasLt`。
