# XMS-CASPT2 的 A1 残差和子空间常驻

[最新的分段对照](STAGES.md)覆盖单卡分母、积分、跨态复用和 Schur 右端及回代。以下保留当时的实现和数据。

2026-12-21。在一张 24 GiB RTX 3090、4 个物理核和同一份 SA-CASSCF 归档上，新增的常驻迭代相对上一轮 GPU 实现将 PT2 再加速 **1.23–1.93 倍**。与本轮同一构建中的 CPU 路径相比，加速 **1.54–2.94 倍**。开关和适用条件见[使用说明](../../../../docs/gpu/caspt2/README.md)。

## PT2 单独计时

每个体系使用同一 CUDA 可执行文件，轮换 CPU、原 GPU、常驻 GPU 三组顺序。每组独立启动三次，表中列出中位数。CPU 组关闭三个微扰 GPU 开关。原 GPU 组启用 `gpu_subspace` 和 `gpu_rdm`。常驻组加上 `gpu_residual`。两组 GPU 的小 Gram 都可留在 CPU。所有输入均为原生单重态 CSF、SS-SR XMS、冻结核、虚位移 0.2、`maxtile=24`、`auto_codegen=2` 和 `thresh=1e-10`。

**PT2 使用 `METHOD: SMITH` 计时**，包含 MO 变换、RDM、分母、能量迭代及有效哈密顿量，排除 CASSCF、读归档与进程启动。最后一列为带启动和归档的进程时间。单位为秒。

| 体系 | CPU | 原 GPU | 常驻 GPU | CPU / 常驻 | 原 GPU / 常驻 | 进程时间，原 GPU → 常驻 |
|---|---:|---:|---:|---:|---:|---:|
| 富烯 SA3-CAS(6,6) | 0.94 | 0.85 | 0.61 | 1.54× | 1.39× | 1.54 → 1.26 |
| 环氧乙烷 SA3-CAS(6,7) | 4.59 | 3.01 | 1.56 | 2.94× | 1.93× | 3.78 → 2.30 |
| 噁唑 SA8-CAS(12,10) | 9.42 | 6.95 | 5.64 | 1.67× | 1.23× | 7.70 → 6.32 |
| 反式二苯乙烯 SA5-CAS(10,10) | 32.24 | 25.26 | 13.27 | 2.43× | 1.90× | 26.93 → 14.84 |

[前三例逐次记录](results/a1-small/results.json)与[反式二苯乙烯逐次记录](results/a1-dz/results.json)包含输入开关、工作量、计时、峰值 RSS 和全精度物理量。运行使用单个 MPI 进程，OpenMP 和 MKL 各 4 线程，GCC 12、Intel MPI、MKL、CUDA 12.9。计时不含设备排队，未挂分析器。前几例的部分样本与其他核上的诊断程序编译或 CPU 测试重叠。比较使用本轮同场基线，[此前的数据](BASELINE.md)单独保留。

## 时间花在哪里

[原来的求解器](../../../../src/smith/caspt2/subspace_products.h)每步在 CPU 计算 A1 残差，再向设备上传向量对并取回下一步搜索方向。现在以保留的活性行组成连续向量，设备直接写入待追加的 Krylov 列，子空间装满时保留首列并轮换后面的列。主机只处理小矩阵。除核验模式外，迭代期间无需跨设备传输完整振幅或 σ。每个态收敛后仍在主机回代 aibj 和构造有效哈密顿量。

| 体系 | A1 累计秒，原 GPU → 常驻 | 子空间累计秒，原 GPU → 常驻 | 能量阶段秒，原 GPU → 常驻 | 主机峰值 GiB，原 GPU → 常驻 |
|---|---:|---:|---:|---:|
| 富烯 | 0.739 → 0.318 | 0.203 → 0.030 | 0.57 → 0.34 | 1.13 → 0.79 |
| 环氧乙烷 | 3.804 → 1.282 | 1.471 → 0.227 | 2.44 → 0.98 | 3.47 → 1.48 |
| 噁唑 | 6.663 → 1.983 | 1.271 → 0.342 | 2.87 → 1.54 | 4.15 → 2.59 |
| 反式二苯乙烯 | 35.413 → 5.467 | 5.220 → 1.238 | 18.68 → 6.66 | 16.73 → 11.31 |

`exec_q` 和 `solver` 分别累加各态的残差与子空间时间。常驻残差由同一流上的 CUDA 事件测量，包含归一化和输出组合，初始化和最终下载的时间另计。两个三态体系并发三组，另外两例并发四组。各态工作有重叠，累计时间不能相加代替墙钟时间。

- 反式二苯乙烯的 A1 累计加速 6.48 倍。常驻后 MO 变换和 RDM 加分母仍分别占 2.75 和 2.98 秒。每态显式分配约 3.30 GiB 子空间和 0.71 GiB 残差缓冲区。
- 噁唑的 RDM 与分母合计 3.63 秒，约占 PT2 的 64%。继续加速 A1 对这部分没有直接收益。SMITH 的 Fock、活性修正和双外部指标变换仍使用主机 DF。此次保留该数据流，未使用 Tensor Core 近似或更改收敛条件。

## 数值与迭代

1. 固定归档每例以本轮 CPU 第一次为基准。152 项态能量和 352 项未舍入两两能隙最大绝对差分别为 9.67e−13 和 1.57e−12 Eh，均低于 1e−9 Eh，`failed=0`、`abs_fallback=0`。最大最终残差为 8.08e−11。
2. 四例各态步数依次为 8/8/9、13/16/16、9/9/10/10/10/10/11/11 和 9/9/10/10/10，三组一致。每轮常驻组全部 198 步在 GPU 上完成。环氧乙烷三个态都触发十列子空间重启。共同未收敛步骤的七位小数残差相同。默认末步能量模式没有逐步 XMS 本征能量和能隙。
3. [单独核验](results/a1-verify/results.json)使用更早的 CPU 程序作为终值基准，逐步以同一个输入比较完整 CPU 和 GPU 算子。按[验收规范](../../../../docs/gpu/VALIDATION.md)，1,386 个残差扇区、5,148 项子空间、82 个 D/F Gram 的失败数均为零，绝对门限兜底依次为 0、10、0。三类最大绝对范数误差依次为 6.24e−14、6.52e−14 和 3.26e−13。核验时额外传输完整向量，时间不计入性能表。
4. [独立实卡分块测试](results/check_residual.txt)对四组不对称随机输入比较整块和分块，含单列尾块。28 个完整 σ 扇区均通过，最大绝对误差 9.01e−17，四次零临时空间预算均被拒绝。[子空间单测](results/check_subspace_final.txt)的 195 项也通过，复测输出与首轮逐字节一致。两者均无绝对门限兜底。
5. [1 MiB](results/a1-budget/results.json) 下富烯仅执行 GPU Gram。[600 MiB](results/a1-partial/results.json) 下常驻求解回退，GPU 子空间仍完成 25 步，650 项子空间检查有 1 项使用绝对门限。[隐藏设备](results/a1-hidden/results.json)和[无 CUDA 构建](results/a1-cpu/results.json)均回到 CPU。四项终值均通过。无效布尔值和单独启用 `gpu_residual` 在输入阶段被拒绝。未注入设备执行中断。
6. [独立整程](results/a1-flow/results.json)各测一次，从分子输入分别收敛 CPU 和单卡 RHF、CASSCF 和 XMS。富烯 GPU 的 CASSCF 和 PT2 分别为 0.26、0.51 秒，噁唑为 1.53、6.04 秒。两例 RHF、CASSCF、XMS 终值均通过。XMS 态能量和能隙的最大绝对偏差为 8.05e−11 和 9.35e−11 Eh。富烯 5 个宏步、34 个微步，噁唑 11 个宏步、83 个微步，两端步数一致。富烯没有中间超限，未进入原始 DF 积分核验。噁唑 10 个共同未收敛宏步中，态能量超限 0 步，能隙超限 9 步，最大能隙偏差为 1.18e−10 Eh。噁唑全部 10,000 个活性积分通过，Frobenius 误差 2.13e−15。
7. 计时后修正了逐步日志将先前各步重复计入末步的问题，阶段计时和迭代公式未改。[修正后环氧乙烷](results/a1-timed/results.json)的 45 步全部在设备上完成，315 项残差、1,170 项子空间和 9 项 Gram 核验均通过。CPU 回归覆盖 `TEST_FCI/RDM34_CONTRACTIONS`、`TEST_FCI/RDM34F_BRA_BATCH` 和 `TEST_SMITH/CASPT2_Opt`。未扩展 GPU 梯度、非绝热耦合、多右端或多进程路径。

## 复现

沿用[首轮实验](BASELINE.md)的构建环境、归档与 CSF 表。开发机实验目录为 `experiments/a1-1FJjNqAa`。在项目根目录执行以下命令，输出写入新目录。

```bash
exp="$BAGEL_WORK/experiments/a1-1FJjNqAa"
prev="$BAGEL_WORK/scratch/nevpt2.urqrE7hJ"
exe="$exp/cuda/src/BAGEL"
bench=tools/gpu/research/caspt2
out=$(mktemp -d "$BAGEL_WORK/experiments/a1-repeat.XXXXXXXX")
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
run=(flock "$BAGEL_WORK/.gpu0.lock" taskset -c 4-7)
cases=(fulvene:3 oxirane:3 ox:8 dz:5)
"${run[@]}" python3 -B "$bench/bench.py" "$prev/cases" "$out/perf" --csf \
  --gpu-residual "$exe" --repeat 3 --cases "${cases[@]}"
for variant in gpu resident; do
  python3 -B "$bench/check_results.py" "$out/perf/results.json" --variant "$variant" --gram ox dz
done
"${run[@]}" python3 -B "$bench/bench.py" "$prev/cases" "$out/verify" --csf \
  --cases "${cases[@]}" --variant old="$prev/smith/src/BAGEL" --variant resident="$exe" \
  --options 'resident={"gpu_rdm":true,"gpu_subspace":true,"gpu_residual":true,"gpu_verify":true}'
python3 -B "$bench/check_results.py" "$out/verify/results.json" --variant resident --gram fulvene oxirane ox dz
g++-12 -std=c++17 -O2 -I. "$bench/check_residual.cc" "$exp/cuda/src/cuda_caspt2.o" \
  "$exp/cuda/src/cuda_caspt2_residual.o" -lcublas -lcudart -o "$out/check_residual"
"${run[@]}" "$out/check_residual"
bash tools/gpu/research/build.sh "$exp/cuda" "$out/probe" probe
"${run[@]}" python3 -B "$bench/pipeline.py" "$BAGEL_WORK/bench8-CQjGmW/tables" \
  "$out/flow" "$out/probe/probe" --gpu-residual --cases fulvene ox
```

给 `bench.py` 和 `pipeline.py` 的原命令附加 `--audit` 可以重新检查已有作业。预算测试用 `--gpu-residual` 加 `--verify --gpu-memory-mb 600` 或 `--verify --gpu-memory-mb 1`，核验时加 `--variant resident --fallback budget --gram fulvene`。隐藏设备与纯 CPU 构建分别使用 `--fallback nocard` 和 `--fallback no_cuda`。
