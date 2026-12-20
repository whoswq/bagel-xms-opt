# TPE 的 GPU 度量逆平方根与谱白化

2026-12-20。**单卡 RHF 模块从 10.23 s 降至 5.12 s，进程墙钟从 10.78 s 降至 5.65 s。** 新路径在 GPU 上生成两中心积分、求解特征对并校正白化残差。三次独立收敛得到 −996.30033638090708 Eh。与新做的谱分解补偿 CPU 相差 6.82×10⁻¹² Eh，与[原补偿 CPU](rhf_whitening.md)仍相差 4.94×10⁻⁸ Eh。后者超过 10⁻¹⁰ Eh，故 `gpu.metric_inverse="spectral"` 保持显式启用，原有默认值和验收阈值不变。

[逐次结果](metric_spectral.json)包含每个作业的输入和日志摘要、耗时、能量、显存及三种 CPU 对照。前三组重构试验和两组谱白化均用 CPU 原始度量作了同输入对照。下文将重构舍入、白化关系和最终能量分开检查。

## 计算条件和独立收敛

使用[能量套件](casscf/energy_suite.json)中 `ta.input` 的前两个输入块。TPE 采用项目生成的单体构型，未确认与最初 README 的坐标相同。轨道基组 aug-cc-pVDZ，辅助基组 aug-cc-pVDZ-JKFIT，176 电子，88 个双占轨道，778 个 AO，2876 个辅助函数。计时覆盖从原子初猜到 RHF 收敛的计算，不含 SA2-CAS(8,8)、微扰、梯度和 NAC。

硬件为一张 GeForce RTX 3090 24 GiB 和 Intel Xeon Silver 4310 @ 2.10 GHz。单 MPI 进程绑定 0–7 共 8 个物理核，OpenMP 和 MKL 均用 8 线程。CUDA 12.9，GEMMul8 3.5.7。全部主测作业用 5 组 DIIS 历史，最大 100 步，残差阈值 10⁻¹⁰，各自从原子初猜出发，无共享收敛轨道。三组 CPU 结果均取单次计算。常规 CPU 和原补偿 CPU 沿用[原始记录](rhf_whitening.json)。新补偿 CPU 使用相同的输入文件，单独编译研究程序。

| CPU 参照 | 白化处理 | 收敛能量 / Eh | 最终残差 | RHF / s |
|---|---|---:|---:|---:|
| 常规 CPU | 原 CPU 流程 | −996.30033639599515 | 8.47618e-11 | 469.08 |
| 原补偿 CPU | 对已重构的对称逆平方根做补偿乘法 | −996.30033643029401 | 8.40487e-11 | 638.21 |
| 谱分解补偿 CPU | CPU 独立求特征对，分步应用白化因子 | −996.30033638090026 | 8.39967e-11 | 649.18 |

三组 CPU、上一版 GPU 和本轮 12 次 GPU 计算均为 23 步。下表的两列能量差均为绝对值。每种 18 模谱白化主配置独立启动三次，交错运行并取计时中位数，三次各自的终值完全相同。上一版 GPU 也测了三次。其余配置各一次。

| GPU 路径 | 两中心积分 | 收敛能量 / Eh | 与原补偿 CPU 差 / Eh | 与谱分解补偿 CPU 差 / Eh | RHF / s | 进程 / s |
|---|---|---:|---:|---:|---:|---:|
| 上一版，CPU 对称逆平方根 | CPU | −996.30033643030447 | 1.046e-11 | 4.940e-8 | 10.23 | 10.78 |
| cuSOLVER + FP64 SYRK | CPU | −996.30033592517020 | 5.051e-7 | 4.557e-7 | 5.09 | 5.61 |
| cuSOLVER + 18 模重构 | CPU | −996.30033638296572 | 4.733e-8 | 2.065e-9 | 5.06 | 5.60 |
| cuSOLVER + 20 模重构 | CPU | −996.30033638294799 | 4.735e-8 | 2.048e-9 | 5.03 | 5.56 |
| 谱白化，18 模投影 | CPU | −996.30033638090981 | 4.938e-8 | 9.550e-12 | 5.14 | 5.67 |
| **谱白化，18 模投影** | **GPU** | **−996.30033638090708** | **4.939e-8** | **6.821e-12** | **5.12** | **5.65** |
| 谱白化，20 模投影 | CPU | −996.30033638090799 | 4.939e-8 | 7.731e-12 | 5.18 | 5.71 |
| 谱白化，20 模投影 | GPU | −996.30033638090754 | 4.939e-8 | 7.276e-12 | 5.16 | 5.74 |
| 谱白化，18 模投影，26% 显存预算 | CPU | −996.30033638090890 | 4.939e-8 | 8.640e-12 | 6.53 | 7.02 |

**验收按参照分别统计。** 以谱分解补偿 CPU 为参照，9 次谱白化 `failed=0`，3 次显式 GPU 重构 `failed=3`。与原补偿 CPU 和常规 CPU 分别比较，本轮各为 `failed=12`。所有收敛能量检查 `abs_fallback=0`。GPU 两中心积分加 18 模投影的三次主测相对常规 CPU 均差 1.509×10⁻⁸ Eh，最终残差 8.40030×10⁻¹¹。相对谱分解补偿 CPU，第 0 步能量差为 1.278×10⁻¹⁰ Eh，最终为 6.821×10⁻¹² Eh。第 0 步只作轨迹诊断。

## 为什么继续提高重构模数仍然不够

[上一次白化检查](precision/README.md)用固定的逆平方根 $M$ 和三中心积分 $B$ 检验乘积 $MB$。原补偿 CPU 也以已经舍入到 FP64 的 $M$ 为起点。补偿这个乘法无法改变构造 $M$ 时的误差。本次向前追到库仑度量 $J$ 的特征分解 $J=U\Lambda U^{\mathsf T}$。对保留的特征值取 $X_i=U_i\lambda_i^{-1/4}$，其余列置零。原实现用 $M=XX^{\mathsf T}$ 生成对称逆平方根。

先固定 CPU 的原始 $J$、MKL DSYEV 特征对和列缩放。CPU、GPU 得到的 $X$ 共 8,271,376 个 FP64 元素逐字节相同。用[主机检查程序](check_spectral.cc)对全部元素做独立的分段乘法，对照舍入到 FP64 的结果。这里的误差是**两个 FP64 结果之差**，受舍入和分段参考自身精度限制。

| 固定 $X$ 的重构方法 | Frobenius 绝对误差 | 相对误差 | failed | abs_fallback |
|---|---:|---:|---:|---:|
| CPU MKL DGEMM | 1.563e-11 | 7.999e-16 | 0 | 0 |
| GPU cuBLAS DSYRK | 4.636e-11 | 2.373e-15 | 0 | 0 |
| GPU Ozaki II 18 模 GEMM | 9.065e-16 | 4.640e-20 | 0 | 0 |
| GPU Ozaki II 20 模 GEMM | 9.034e-17 | 4.624e-21 | 0 | 0 |

四种重构均满足矩阵范数门限。为了检查后续能量的敏感性，另用隔离的诊断程序将同一批 CPU 特征对产生的两个 $M$ 依次交给相同的 GPU RHF。CPU DGEMM 生成的矩阵与原程序的 $M$ 逐字节相同，复现了 −996.30033643030447 Eh。只改用 20 模重构，终值为 −996.30033638340410 Eh，移动了 **+4.69004×10⁻⁸ Eh**。这项替换保持了特征向量、截断和后续 GPU 算法。该诊断使用 CPU 特征对，表中主测使用 GPU 特征对，二者分别记录。

保留的最小特征值约 1.844×10⁻⁸，最大约 4723.35，比值约 2.56×10¹¹。矩阵整体范数对大元素更敏感，但实际白化中许多大项相消，微小的逐元素差异能显著改变某些投影。即使 $XX^{\mathsf T}$ 的累加更精确，存储 $M$ 仍有一次逐元素舍入。GPU 特征对下从 18 模提升到 20 模只移动了 1.77×10⁻¹¹ Eh。为此接下来直接改变白化的计算顺序。

## 把逆平方根分步作用于三中心积分

在 RHF 的 J/K 收缩中，辅助指标只通过内积进入结果。令 $P$ 为保留方向的对角掩码，严格按 $\lambda_i>10^{-8}$ 选取，$D_{ii}$ 在保留方向上为 $\lambda_i^{-1/2}$，其余为零。初始 $V=U$。精确算术下，左白化因子 $W=DV^{\mathsf T}$ 满足下式。

$$ (WB)^{\mathsf T}(WB)=B^{\mathsf T} U D^2 U^{\mathsf T} B=(MB)^{\mathsf T}(MB) $$

因此可先高精度计算 $V^{\mathsf T} B$，再乘 $D$，省去显式重构 $M$ 及左侧的正交旋转。两种白化结果的辅助坐标不同，不能逐元素比较 $WB$ 和 $MB$。GPU 在[流水线](../../../src/df/cuda/pipeline.cuh)中把缩放与布局变换合并。CPU 的[独立诊断版本](metric_reference.py)从几何重新计算两中心积分，单独用 CPU 求解特征对，对半变换后的积分用三次分段 DGEMM 计算投影，再乘权重。库仑项的回投用 `long double` 累加 $W^{\mathsf T}$。它不读 GPU 轨道、特征对或迭代结果，也不使用 GPU 残差校正。

**分步投影和残差校正的作用不同。** 早期三核诊断中，GPU 两中心积分加未校正的分步投影已得到 −996.30033638090163 Eh，接近新 CPU 结果。校正的目的是提高保留空间白化的精度。终值接近本身无法检验白化关系。诊断作业不参与八核计时。

[校正实现](../../../src/df/cuda/metric.cuh)保留一份原始 $J$，用 20 模 Ozaki II 评估 $H=V^{\mathsf T}(JV)$。利用对称性取较小特征值对应的 $JV$ 列形成两个三角区。目标为 $WJW^{\mathsf T}=P$，白化残差和一步更新为

$$ R=DHD-P,\qquad W_{\rm new}=(I-\tfrac{1}{2} R)W. $$

在保留空间，精确算术给出 $R_{\rm new}=-3R^2/4+R^3/4$，故足够小的残差二次衰减。实现保持权重单独存放，按 $V\gets VC$ 更新，其中保留块 $C_{ij}=\delta_{ij}-R_{ij}D_{ii}/(2D_{jj})$，其余保持单位阵。丢弃方向永不参与除法。这里不再要求更新后的 $V$ 为正交特征向量。

按 $\lVert R\rVert_F/\sqrt{\mathrm{rank}(P)}\leq10^{-12}$ 自适应停止，最多三次校正。非有限、$\lVert R\rVert_F\geq1$ 或更新后仍超限均报错。本例保留 2874 个方向，丢弃 2 个，最大丢弃特征值约 7.594×10⁻⁹。两组各校正两次，GPU 自测相对残差分别从 3.99×10⁻⁷ 降至 2.00×10⁻¹³、从 9.31×10⁻⁷ 降至 2.46×10⁻¹³。

## 独立核验整个保留空间

用[独立 GPU 检查程序](check_spectral.cu)读取 CPU 原始度量，另从单独的插桩程序导出 GPU 实际生成的度量及因子。对每一组，主机用相应原始 $J$、$V^{\mathsf T}$ 和 $D$ 计算完整 $D[(V^{\mathsf T} J)V]D$。这一乘法顺序与 GPU 不同，不做三角区替换，所有非对角元素均进入范数。

主机检查将每个输入行或列按二进制网格拆成四段。这里每段 20 位，每次矩阵乘法用 MKL 计算段下标之和小于 4 的十项，用 binary128 合并，输出一次舍入至 FP64。两次大乘法之间也有 FP64 舍入。它是独立的高精度近似，并非整个矩阵乘积的精确值。固定输入的矩阵 $A$ 与参照 $T$ 采用项目门限。

$$ \lVert A-T\rVert_F \leq \max\bigl(10^{-12}\max(\lVert A\rVert_F,\lVert T\rVert_F),10^{-12}\bigr) $$

取 $T=P$ 时本例容差约为 5.36×10⁻¹¹。下表是 CPU 重算结果，和 GPU 的内部停止判据分开记录。

| 原始度量 | 因子来源 | 绝对残差 | 相对残差 | failed | abs_fallback |
|---|---|---:|---:|---:|---:|
| CPU | CPU DSYEV，未校正 | 2.246e-6 | 4.190e-8 | 1 | 0 |
| CPU | GPU Dsyevd，未校正 | 2.138e-5 | 3.987e-7 | 1 | 0 |
| CPU | GPU，两次校正 | 1.409e-11 | 2.628e-13 | 0 | 0 |
| GPU | GPU，两次校正 | 1.442e-11 | 2.689e-13 | 0 | 0 |

**这项检验只覆盖已选子空间。** 它不能证明截断附近的向量与精确投影一致，不能验证原始积分的物理误差，也不能排除不同实现共有的系统偏差。谱分解补偿 CPU 提供额外的独立收敛能量，其未校正的因子本身也没有通过上表的矩阵检查。目前没有将任何一组收敛能量认定为精确解。

## 时间和调度

| 阶段 / s | 谱分解补偿 CPU | 上一版 GPU | GPU 生成度量并做谱白化 |
|---|---:|---:|---:|
| 分子模块 | 11.54 | 0.03 | 0.03 |
| 度量准备及求解 | 未单列 | 5.70，CPU | 0.469，GPU |
| 其中 FP64 特征分解 | 未单列 | 未单列 | 0.320 |
| 其中生成因子、检查和两次校正 | 未单列 | — | 0.145 |
| 三中心准备和白化 | 未单列 | 0.77 | 1.02 |
| SCF 启动 | 43.27 | 0.39 | 0.33 |
| 迭代中的 Fock 构造 | 590.51 | 未单列 | 未单列 |
| 迭代中的占据轨道 J/K，含复核 | 未单列 | 2.333 | 2.281 |
| 其中 14 模复核 | — | 0.394 | 0.341 |
| DIIS、对角化、后处理 | 0.73 / 7.64 / 0.22 | GPU，未分列 | GPU，未分列 |
| **RHF 模块** | **649.18** | **10.23** | **5.12** |
| **进程墙钟** | **661.99** | **10.78** | **5.65** |

主要收益来自把 CPU 度量求逆移到 GPU。GPU 三中心准备比旧版多 0.25 s。原来它与 CPU 求逆部分重叠，不能直接按单项时间相加。新 GPU 三次 RHF 为 5.12、5.09、5.14 s，进程为 5.65、5.62、5.66 s。CPU 诊断程序保留原始 Geometry 构造并重新求解度量，且逐次对白化投影做补偿，耗时用于估计核验成本。CPU 运行时另有诊断和编译任务绑定其他核，正式 GPU 复测在 CPU 结束后串行进行。

- **精度分配。** GPU 用 FP64 两中心积分和 cuSOLVER 特征分解，20 模 Ozaki II 检查和校正，18 模投影三中心积分。GEMMul8 采用 INT8 余数乘法和 FP64 输入输出。交换收缩用 12 模，最终提高至 14 模复核，共 24 次占据轨道 J/K。自适应轨道试算允许 FP32，GPU 生成度量的主测接受 1 次，末步轨道检查为 FP64。CPU 仍负责控制、秩判定和少量标量检查。
- **存储分配。** 工作区按可用显存和库查询缩小乘法面板。连一列编码都放不下时，受保护的乘法转用 GPU 补偿点积。原始度量和校正矩阵仍需足够的设备空间。主测 `memory_fraction=0.95`，2876 个辅助面全部驻留，跟踪峰值 21.42 GiB，迭代内显式上传 0 B、下载 844 B。限制为 0.26 时，2400 个面驻留，476 个面存入主机，跟踪峰值 6.02 GiB，24 次合计上传 25,220,719,104 B。峰值不含 CUDA 上下文和库内部工作区。
- **接口限制。** 该因子只支持左白化。后续 CASSCF 独立准备对称度量，不把非对称因子当作 $M$ 复用。Oxazole SA8-CAS(12,10) 接续测试到达 CASSCF 终值，水分子两端独立 RHF 差 4.263×10⁻¹⁴ Eh。两项是功能检查，未计入 TPE 性能统计。禁用流水线时显式请求谱白化会报错。

## 复算

沿用[构建指南](../README.md)中带 cuSOLVER 和 GEMMul8 的构建环境。`CUDA_BUILD` 为编译完成的构建树，`BAGEL` 为相应可执行程序，`out` 为新的输出目录，均用绝对路径。以下命令在仓库根目录执行。研究程序仅替换独立可执行文件中的 RHF 实现。

```bash
export CUDA_VISIBLE_DEVICES=0 I_MPI_FABRICS=shm OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export OMP_PROC_BIND=close OMP_PLACES=cores OMP_MAX_ACTIVE_LEVELS=2 OMP_STACKSIZE=1G
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE KMP_BLOCKTIME=0 OMP_WAIT_POLICY=PASSIVE
mkdir -p "$out"
python3 - "$out/ta.json" <<'PY'
from pathlib import Path
import json, sys
blocks = json.loads(Path("tools/gpu/research/casscf/energy_suite.json").read_text())["ta"]["input"][:2]
blocks[0]["gpu"].update(metric_inverse="spectral", reference_metric=False, ozaki2_metric_moduli=18)
Path(sys.argv[1]).write_text(json.dumps({"bagel": blocks}, indent=2))
PY
bash tools/gpu/research/build.sh "$CUDA_BUILD" "$out/ref" spectral_cpu
taskset -c 0-7 python3 -B tools/gpu/benchmark.py "$BAGEL" "$out/ta.json" "$out/runs" \
  --cpu-binary "$out/ref/spectral_cpu" --compensated-cpu --cpu-repeat 1 --repeat 3 --modes resident
```

检查 `results.json` 中的 `cpu_reference=spectral_compensated_df`。去掉 `--cpu-binary` 会改用常规构建的原补偿 CPU，预期本例会报告超限。基准脚本在首次失败时停止。为了保留失败对照，本次主测逐个文件独立运行，再用 `benchmark.py` 的解析、后端检查和绝对能量门限逐项复核。设置 `reference_metric=true` 即固定 CPU 两中心积分。对称重构试验分别设置 `metric_inverse=fp64` 和 `metric_inverse=ozaki2_gemm`，后者用 18 或 20 模。

集群原始目录为 `/home/cbwang/bagel-opt-gpu/metric-refine-1220`。`cpu/spectral.*` 为新 CPU 记录，`measured/` 为正式 GPU 记录，`v2/bagel` 为测量程序。集群使用增量对象链接，`cpu/link.sh` 和 `v2/link.sh` 保留链接方式。`gram/` 保存固定 $X$ 的重构检查，`actual/` 保存插桩导出的 GPU 度量与因子。原始数据及中间矩阵留在集群，仓库内保存摘要和校验值。

以下命令复核独立残差。可用项目 CUDA 构建树的 `NVCCFLAGS`。主机需支持 `__float128` 并提供 MKL。`raw.bin` 为列主序 FP64 原始度量，以其下三角为准。因子文件为列主序 $V^{\mathsf T}$ 后接 $D$ 的对角元素。无参运行还会检查负、零、恰好等于截断值的特征值和奇数阶边界。

```bash
study=/home/cbwang/bagel-opt-gpu/metric-refine-1220
read -r -a flags <<<"$(sed -n 's/^NVCCFLAGS = //p' "$CUDA_BUILD/src/Makefile")"
nvcc -O3 "${flags[@]}" -I. tools/gpu/research/check_spectral.cu \
  -lcusolver "$GEMMUL8_ROOT/lib/libgemmul8.a" -lcublasLt -lcublas -o "$out/check_spectral"
g++-12 -O3 -std=c++17 -fopenmp -I"$MKLROOT/include" tools/gpu/research/check_spectral.cc \
  -L"$MKLROOT/lib" -lmkl_intel_lp64 -lmkl_intel_thread -lmkl_core -liomp5 -lpthread -lm \
  -o "$out/check_residual"
"$out/check_spectral"
"$out/check_spectral" 2876 1e-8 "$study/raw.bin" "$out/factors.bin"
"$out/check_residual" 2876 "$study/raw.bin" "$out/factors.bin"
"$out/check_residual" 2876 "$study/actual/device-raw.bin" "$study/actual/device-factors.bin"
(cd "$study/gram" && "$out/check_residual" --gram 2876 hostX cpuMM gpuSYRK gpu18 gpu20)
```
