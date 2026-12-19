# RHF 的 GPU 度量白化与并行启动

2026-12-19，单张 RTX 3090。[逐次数据](metric_subspace.json)记录各次耗时、迭代次数、能量和验收结果。测试延续[同步求解基线](metric_inverse.md)的 TPE 单体，778 个 AO、2876 个辅助函数、88 个占据轨道。启用常驻 SCF，使用 CUDA 12.9、cuSOLVER 11.4.3.1、GEMMul8 3.5.7 compact（Gram 分块 512），单进程，OpenMP 和 MKL 各 12 线程。

## 完整 RHF

同一可执行文件，每种设置启动 5 个新进程，轮换运行顺序。均由 CPU 计算同一组二中心积分，三中心积分、18 模白化、12 模交换和 SCF 都在 GPU 上执行。每一列独立取中位数。CPU 行仅把度量求逆留在 CPU 上。

| `metric_inverse` | 首次求逆或构造白化因子 | 主线程等待及 SCF 准备 | 三中心积分与准备 | 进程墙钟 | 墙钟范围 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cpu` | 1.480 s | — | 0.74 s | 7.513 s | 7.461–7.563 s |
| `fp64` | 0.418 s | 0.34 s | 1.10 s | 6.668 s | 6.639–6.684 s |
| `ozaki2` | 0.518 s | 0.44 s | 1.09 s | 6.776 s | 6.753–6.796 s |
| `ozaki2_gemm` | 0.451 s | 0.38 s | 1.03 s | 6.652 s | 6.623–6.661 s |
| `projected_cholesky` | 0.203 s | 0.12 s | 1.10 s | **6.472 s** | 6.455–6.487 s |

求逆时间来自 CPU 的 `computing inverse` 或 GPU 的 `CUDA_METRIC total_s`，后者包括上传、申请工作区和首次调用开销。等待列只计 GPU 与 CPU 并发后主线程的剩余等待及 SCF 状态初始化。CPU 求逆期间 GPU 已经预取三中心积分，GPU 求逆完成后才开始预取。各阶段有重叠，不能直接相加。

三种全谱方法均花约 345 ms 做 FP64 本征分解。首次缩放与重构分别花 59.7、158.8 和 93.7 ms。FP64 首次求逆最快。Ozaki II GEMM 与后续白化共用部分内核，整次 RHF 的中位数比 FP64 低 16 ms，两组范围重叠。

投影 Cholesky 把整次 RHF 用时相对 CPU 求逆缩短 13.9%，相对全谱 Ozaki II GEMM 缩短 2.7%。首次构造中，Cholesky 分解约 27 ms，三角求逆 98 ms，子空间迭代 43 ms，校验 21 ms。稳态 J/K 仍为 84.57 ms/轮，含初猜共 31 次，合计 2.768 s。继续优化一次性求逆的收益已经有限。

## 省去全谱分解

在相同的原始矩阵上，比较预热一次后 3 次本征分解的中位数，单位为 ms。测量包含求解和状态回读，排除矩阵上传、工作区分配与重构。两套库各模式均删除 2 个方向。第二套库只在隔离的测试进程加载。

| cuSOLVER | 下三角 Dsyevd | 上三角 | 补齐行距 | Xsyevd | Dsyevdx 求保留部分 | Jacobi |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 11.4.3.1 | 296.79 | 349.79 | 297.46 | 298.12 | 297.40 | 19037.54 |
| 11.7.5.82 | 321.65 | 321.83 | 321.61 | 321.83 | 322.04 | 19048.32 |

[投影 Cholesky](../../../src/df/cuda/metric_subspace.cuh)针对只需左乘一次白化因子的 DF 流程。令 $J=LL^T$，$G=L^{-1}$，$U$ 为被截断方向的标准正交基。若 $J$ 正定且 $U$ 精确，则

$$
W=G(I-UU^T),\qquad
W^TW=(I-UU^T)J^{-1}(I-UU^T)=J^+_\tau.
$$

其中 $J^+_\tau$ 只对 $\lambda>\tau$ 的方向取倒数。$W$ 通常不对称，仅允许用于 `gpu.pipeline=true` 的左乘白化。直接法需要连续应用两次对称逆平方根，不能把 $W$ 代入。

取 12 列确定性起始向量，做 14 步逆子空间迭代。每步对 $Y=G^TGX$ 的小矩阵 $Y^TY$ 做 FP64 本征分解并归一化，估计最小本征值和对应方向。对候选的 $r$ 列检查正交性、原问题和逆问题残差，再尝试分解

$$
J-1.001\tau I+2\tau UU^T.
$$

若遗漏了低于阈值的方向，秩为 $r$ 的更新无法使上式正定。该检查用于筛选候选秩，不能保证能量精度。遇到非正定输入、块容量耗尽、靠近阈值或残差过大等情况，释放临时空间，用保留的下三角输入回退到 `ozaki2_gemm`。CUDA 调用错误仍会报错。

单独测试每次都重新上传矩阵并分配临时空间，预热两次后取 7 次中位数。投影路径为 119.65 ms。[同步求解测试](metric_inverse.md)中预分配工作区的全谱 Ozaki II SYRK 为 311.58 ms。前者得到一般白化因子，后者生成对称逆平方根，比较对象是完成白化准备所需的时间。

## 并行启动的单独对照

[启动代码](../../../src/scf/hf/cuda/rhf_cuda.cc)在独立的 GPU 管线、CPU 提供原始度量、没有预建或延迟主机 DF 且辅助基数量至少为 2048 时，提前提交 GPU 求逆，让 CPU 同时构建 AO 正交化矩阵。显存预算按主线程已分配量扣减，工作线程结束后汇总分配峰值和传输量。

单独交错测试 `ozaki2_gemm` 开启并行前后各 5 次。GPU 记录的求逆中位数从 422.7 增至 450.4 ms，主线程计时区间从 0.45 降至 0.37 s，整次 RHF 从 6.669 降至 6.630 s。10 次能量、残差和迭代数一致。收益较小，仍会受到 CPU 竞争和运行波动影响。

## 数值检查

**四条 GPU 路径在 TPE 上均未达到能量容差，默认继续使用 CPU 求逆。** 25 次均在 30 轮收敛。参考能量为 −996.30033648851349 Eh，验收容差约为 9.96e−10 Eh。FP64、Ozaki II SYRK、Ozaki II GEMM 和投影 Cholesky 的绝对差依次为 5.63e−7、1.06e−7、1.06e−7 和 1.07e−7 Eh，20 次实验共 `failed=20`、`abs_fallback=0`。CPU 对照组 `failed=0`、`abs_fallback=0`。原有四个选项与各自改动前的能量相比均无新增失败。

- TPE 投影路径删除两个方向，原问题残差约 1.43e−12，逆问题残差约 2.12e−15，正交性误差约 3.47e−15。按 $W^TW$ 对照 CPU 白化因子对应的 Gram 矩阵，相对 Frobenius 误差约 1.96e−5，`failed=1`、`abs_fallback=0`。
- 水分子无截断，18 轮收敛，能量差 8.10e−13 Eh，`failed=0`、`abs_fallback=0`。改用 GPU 二中心积分及限制显存比例到 0.26 的两个独立 TPE 测试分别用时 6.510 和 7.778 s，对常规 CPU 求逆参考共 `failed=2`、`abs_fallback=0`。
- 将 TPE 的 `molecule.thresh_overlap` 改为 `1e-6`，实际截断 35 个方向，触发回退。与同阈值直接走 `ozaki2_gemm` 的能量、SCF 残差和轮数一致，`failed=0`、`abs_fallback=0`。回退后完整求逆耗时 582 ms，直接求解为 451 ms。

## 复算

沿用[矩阵导出与构建方法](metric_inverse.md#复算)。在项目根目录运行以下独立测试，按本机 GPU 替换目标架构。

```sh
for name in metric_eigh check_metric_subspace
do
  nvcc -std=c++17 -O3 -arch=sm_86 -DBAGEL_CUSOLVER -I. \
    "tools/gpu/research/$name.cu" -lcusolver -lcublas -o "$out/$name"
done
"$out/metric_eigh" 2876 1e-8 "$out/raw.bin" "$out/cpu.bin" 3 lower upper padded generic range jacobi
"$out/check_metric_subspace"
"$out/check_metric_subspace" 2876 1e-8 "$out/raw.bin" "$out/cpu.bin"
```

无参数测试检查满秩、旋转后降秩、显存预算不足、非正定、奇异、等于阈值、接近阈值和超过子空间容量的样例。最后一条命令对当前 TPE 样本返回 1，表示矩阵对照未通过。

完整测试用 `tpe1-resident.json`，打开 `molecule.gpu.profile` 和 `reference_metric`，轮换表中的 `metric_inverse`。用 [analyze.py](analyze.py) 解析日志。`CUDA_METRIC` 中的 `residual` 是被截断子空间的残差，结果文件记为 `metric_residual`，与 `RHF_RESULT` 的 SCF 残差分别保存。
