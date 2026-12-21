# 复算 TPE 的态平均和活性空间对照

只计算四套主方案的能量时，按[标准程序输入示例](../../../../../docs/gpu/REFERENCE.md#tpe-state-averaging-inputs)运行即可。检查现有运行记录和数值表时，使用[离线核对程序](../data/README.md)。下文用于从轨道、CI 和日志重建研究记录。

所有路径以集群项目目录为基准。复用 ABCD 的[诊断输入](../diagnostic_inputs.json)、CSF 表、快照与积分，新增测量写入空目录。单卡串行运行，GPU 编号和 CPU 亲和性掩码只代表本次分配。普通运行不需要诊断程序。

## 离线重建报告

要求 NumPy、SciPy。`base` 下包含 `sa3-1220` 和 `fast-spectral-1220`，每次运行需要 `input.json`、`run.log`、`run.time`、`exit.txt`、`initial.bin` 及 `snapshots/` 中的轨道、CI 和自旋串。重启实验还保留 `seed.bin`。分析仅读取文件，预先存档的 `stability-1220/H.bin` 用于检验分子对称操作。

```bash
root=$BAGEL_WORK
base=$root
here="$root/source/tools/gpu/research/casscf/sa3"
common="$base/stability-1220"
python="$root/gpu4study/py/bin/python"
out=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$python" -B "$here/test_compare.py"
"$python" -B "$here/compare.py" "$base" "$common/H.bin" >"$out/results.json"
"$python" -B "$here/export.py" "$out/results.json" "$out/benchmark.csv"
"$python" -B "$here/viewer.py" --results "$out/results.json" --output "$out/overlap.html"
```

[配对程序](compare.py)按闭壳数较小的一方建立共同闭壳。把原先多出的双占据轨道加入每个 $\alpha$ 与 $\beta$ 字符串的头部，保留原来的占据次序和相位。以 $C_L^{\mathsf T}S C_R$ 为轨道重叠，分别求两个自旋的行列式重叠矩阵 $A,B$。CI 向量用行列式系数矩阵 $D_i$ 表示，多电子重叠为

$$ M_{ij}=\langle D_i^L,A D_j^R B^\mathsf T\rangle_F. $$

程序先归一化，再用带符号的矩阵计算奇异值。输出的单个元素取绝对值。配对用 $D_2$ 的四种几何操作，对三态解以 $\lVert M_{1:2,1:2}\rVert_F^2$ 最大为准，涉及原始两态解时另保留所有可用根的重叠平方和。每个配对内所有根使用同一种几何操作。相邻宏步直接比较原坐标，不额外旋转。换序标志仅表示非对角配对的重叠平方和大于同序配对，应同时查看两个奇异值和各个矩阵元。投影权重 $\lVert A D_j^R B^\mathsf T\rVert_F^2$ 包含左组整个 CAS 的行列式，不能解释为前三根的重叠平方和。

## 重解原 SA2 轨迹的第三根

[扫描程序](third_root.py)先检查三中心张量的字节数和 CSF 表结构。每个宏步只计算活性有效单电子积分和活性双电子积分，求能隙时共同的闭壳标量相消。验证两根与存档 CI 的配对以及原始能隙。原始路径有拒步或末态未收敛时中止，以免错误拼接轨迹。

```bash
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
taskset -c 0-7 "$python" -B "$here/third_root.py" \
  "$common" "$root/cas-iter/cas8.bgcsf" "$out/third_root.json" \
  "$base/abcd-1220/cpu/C" "$base/fast-spectral-1220/resume20" "$base/abcd-1220/cpu/D"
```

八轨道和十轨道的五根重解、轨道 Hessian 和位移检验分别见[八轨道复算脚本](stability/replay.sh)和[十轨道数值检查](large/README.md)。另有[独立 PySCF 验证及自然轨道投影](active/README.md)。

## 重跑 GPU 能量

需要完整 CUDA 构建、cuSOLVER、GEMMul8 和与该构建一致的运行库，`CUDA_BUILD` 指向构建根目录。所有输入中的 `csf_table` 须指向对应的单重态表。`sa2` 和 `full` 两个模式分别加入两根和三根存档。`seed` 模式直接载入指定的完整 MO 帧和已白化的公共 DF 张量。

```bash
export CUDA_VISIBLE_DEVICES=0
lock="$root/.gpu0.lock"
bash "$here/gpu/build.sh" "$CUDA_BUILD" "$out/two" sa2
bash "$here/gpu/build.sh" "$CUDA_BUILD" "$out/three" full
bash "$here/gpu/build.sh" "$CUDA_BUILD" "$out/restart" seed
input="$here/gpu/full/input.json"
"$python" -B "$here/expand.py" "$input" >"$out/cas10.json"
"$python" -B "$here/expand.py" "$input" --states 2 >"$out/sa2expanded.json"
"$python" -B "$here/expand.py" "$input" --added-occupied 81 >"$out/alt.json"
gpu="$out/sa3-1220/gpu"
mkdir -p "$gpu" "$out/fast-spectral-1220"
taskset -c 8-11 bash "$here/../spectral/run.sh" "$out/two/measure" \
  "$out/fast-spectral-1220/resume20" "$lock" --cumulative
taskset -c 8-11 bash "$here/gpu/run.sh" "$out/three/measure" "$input" "$gpu/full" "$lock"
taskset -c 8-11 bash "$here/gpu/run.sh" "$out/three/measure" "$out/cas10.json" "$gpu/expanded" "$lock"
taskset -c 8-11 bash "$here/gpu/run.sh" "$out/two/measure" "$out/sa2expanded.json" "$gpu/sa2expanded" "$lock"
taskset -c 8-11 bash "$here/gpu/run.sh" "$out/three/measure" "$out/alt.json" "$gpu/alt" "$lock"
```

### 两对初猜

[准备脚本](seeds/prepare.py)使用 CPU C、D 的两份存档。默认保留 SA2 收敛时双占据和活性区的 92 列，用原稳定性检查的正交补补齐虚轨道。`--initial` 读取 CPU C、D 刚进入 CASSCF 时已经重排的 778 列 RHF 轨道，检查矩阵形状和轨道正交性。四个重启输入中的 `active=85…92` 都指已经重排的列，不再按 RHF 原始编号选第二次。使用共同的 CPU 谱补偿积分，RHF 能量作为初猜元数据输入。

```bash
mkdir -p "$out/input" "$out/sa3-1220/seeds"
"$python" -B "$here/seeds/prepare.py" "$base/abcd-1220" "$common" "$out/input"
"$python" -B "$here/seeds/prepare.py" "$base/abcd-1220" "$common" "$out/input" --initial
for tag in C D rhf-C rhf-D; do
  taskset -c 8-11 bash "$here/gpu/run.sh" "$out/restart/measure" \
    "$out/input/$tag/input.json" "$out/sa3-1220/seeds/$tag" "$lock"
done
```

为隔离态平均数的影响，在同一 GPU 后端重复 C、D 两份 RHF 初态，保留重启模式的所有自适应开关，只改变 `nstate`。两态驱动与三态驱动的诊断输出分别按对应的根数编译。

```bash
bash "$here/gpu/build.sh" "$CUDA_BUILD" "$out/restart2" seed2
for k in C D; do
  "$python" -c 'import json,sys; a=json.load(open(sys.argv[1])); a["bagel"][-1]["nstate"]=2; print(json.dumps(a,indent=2),end="")' \
    "$out/input/rhf-$k/input.json" >"$out/input/two-$k.json"
  taskset -c 8-11 bash "$here/gpu/run.sh" "$out/restart2/measure" \
    "$out/input/two-$k.json" "$out/sa3-1220/seeds/two-$k" "$lock"
done
```

### 备选空间达到宏步上限后的重启

本次 `gpu/alt` 到达 300 个宏步上限，驱动脚本按预期返回非零。只有日志明确给出达到上限、最后一次求值完整且未报告收敛时，比较程序才将其放入 `limited`。重启保留最后一次已求值的 93 列 MO，以 AO 重叠为度量补齐虚轨道。重启使用 CPU D 的共同积分，重新初始化 CI 与信赖域。它不是原进程的无缝续算。

```bash
"$python" -B "$here/seeds/continue_alt.py" "$gpu/alt" "$out/input/C" "$common" "$out/input/continued"
taskset -c 8-11 bash "$here/gpu/run.sh" "$out/restart/measure" \
  "$out/input/continued/input.json" "$out/sa3-1220/seeds/continued" "$lock"
```

### 独立 CPU 轨道优化

[CPU 对照](seeds/cpu.sh)从原 CPU D 的 RHF 轨道开始，只将输入的态数改为 3。CPU 重新生成二、三中心积分并做补偿谱白化。比较程序直接核对重排后的轨道与 ABCD 的 CPU D 初态，并检查白化日志。重新生成的张量未作全量逐字节比较。

```bash
mkdir -p "$out/sa3-1220/cpu"
bash "$here/gpu/build.sh" "$CUDA_BUILD" "$out/cpu-driver" cpu
taskset -c 0-7 bash "$here/seeds/cpu.sh" "$out/cpu-driver/measure" \
  "$base/abcd-1220/cpu/D/input.json" "$out/sa3-1220/cpu/D" "$out/cpu.lock"
```

完成后将离线分析的第一项输入目录改为 `$out`，继续使用原 `$common/H.bin`。宏步按实际求值次数统计，含编号 0，日志中的最后编号通常比表中的宏步总数小 1。自适应调度使用实测速率，重复运行的微步数、分支和耗时都可能变化。
