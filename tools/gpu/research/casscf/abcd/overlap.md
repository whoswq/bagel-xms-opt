# TPE 的 RHF 初态与 CASSCF 电子态跟踪

[ABCD 对照](README.md)使用 [TPE 的三组 RHF 精度实验](../../rhf_precision.md)中四套独立收敛的轨道。单个轨道的符号和简并空间中的旋转都能改变系数矩阵。这里用子空间主角衡量轨道变化，用完整的多电子波函数重叠检查电子态是否仍能对应。

## 进入 CASSCF 前的差异

TPE 采用 aug-cc-pVDZ 和 aug-cc-pVDZ-JKFIT，态平均 SA2-CAS(8,8)。在原始 778 个 RHF 轨道中指定第 80、86、87、88、104、109、111、112 列，编号从 1 起。这些轨道包含四个双占轨道和四个虚轨道，另有 84 个非活性双占轨道。四份 RHF 轨道均在第 23 次求值时收敛。对每一对结果，以绝对轨道重叠最大为匹配标准，八个活性列的最佳匹配编号都保持不变。

| 两端 RHF 的算法 | 88 个占据轨道 | 84 个非活性轨道 | 8 个活性轨道 |
|---|---:|---:|---:|
| CPU FP64 与 GPU FP64 | 7.624e-6 | 7.245e-6 | 5.808e-4 |
| CPU 谱补偿与 GPU 20 模校正、18 模谱白化 | 2.204e-10 | 2.083e-10 | 2.500e-8 |
| CPU FP64 与 CPU 谱补偿 | 2.547e-9 | 9.330e-9 | 3.590e-8 |
| GPU FP64 与 GPU 20 模校正、18 模谱白化 | 7.624e-6 | 7.245e-6 | 5.808e-4 |

表中数值是最大主角的正弦，越小表示两个子空间越接近。以共同的 AO 重叠矩阵 $S=R^{\mathsf T}R$ 将轨道映射为 $RC$，分别做薄 QR 分解，得到正交基 $Q_a,Q_b$。计算投影残差的谱范数可以避免对非常接近 1 的数求反余弦。

$$ \sin\theta_{\max}=\lVert Q_b-Q_a(Q_a^{\mathsf T}Q_b)\rVert_2. $$

增强精度后两端活性子空间差异缩小约 2.32 万倍，常规 GPU 与另三组差异较大。主角可以检出轨道子空间的差异，不能据此判断哪组是精确解。[六组两两比较及 SHA-256 记录](rhf_subspaces.json)保留了每份轨道的来源、能量、残差和正交性诊断。正交性指标为 $\lVert C^{\mathsf T} S C-I\rVert_F/778$。

### 轨道来源

- 常规 CPU 复用历史 `ta-cpu-1` 计算。先校验输入、日志及初始轨道的 SHA-256，再逆转 `Reference::set_active` 的列重排。在 `start.archive` 中从偏移 149744 起逐字节验证了完整的 778×778 FP64 矩阵。进入 ABCD 时只做一次活性重排。
- 常规 GPU 取自[三次原生 FP64 测量](../../rhf_native_fp64.json)的第一份输出，三份矩阵完全相同。
- 谱补偿 CPU 和谱白化 GPU 的历史测量未保存所需的完整轨道。用独立的[诊断版 RHF](../rhf_orbitals.py)在相同输入上各导出一次，两端各自的收敛能量和残差均复现了原记录。导出时模块耗时分别为 244.43 和 5.15 s。历史 CPU 主测为 649.18 s，单次导出与主测的用时差原因未单独控制，未混入主测统计。
- 每端 A/C 复用其常规轨道，B/D 复用其增强轨道。CASSCF 阶段用共同的未白化两中心和三中心积分，并逐次校验，因而与从头各自计算积分的 RHF 实验有不同的控制条件。

## 电子态重叠

[快照](generate.py)在每次 CI 求解后、自然轨道旋转前同时写出 92 列轨道和两态的行列式系数。对每个自旋，取 84 个非活性轨道和由占据串选出的 4 个活性轨道组成 $C_I^\sigma$。两个行列式之间的重叠由自旋分块的行列式给出。设 $c^p_{IJ},d^q_{KL}$ 分别为左、右两态的展开系数，则实波函数满足

$$ D^\sigma_{IK}=\det\!\left[(C^\sigma_I)^{\mathsf T}S\widetilde C^\sigma_K\right],\qquad
\langle\Psi_p\mid\widetilde\Psi_q\rangle
=\sum_{IJKL} c^p_{IJ}\, D^\alpha_{IK}\,d^q_{KL}\,D^\beta_{JL}. $$

[分析程序](overlap.py)按实际输出的自旋占据串排序读取系数，$\beta$ 指标连续。对公共非活性块做一次奇异值分解，用 Schur 补缩小各子式。小奇异值对应的方向留在子式内，避免不稳定的求逆。两种自旋共用的正交变换行列式符号在乘积中抵消。用自身重叠检查两态的正交性并归一化。输出的是 $2\times2$ 绝对重叠矩阵，消除了每个态的整体符号。

`within` 比较上一次接受的快照与当前试探。`between` 比较同端单因素对照和跨端同名组。原始宏步编号从零开始，拒绝的步保留标记，最终半正则化后的波函数单独按 `final` 比较。若反对角元的平方和超过对角元的平方和，`swap_preferred` 会提示交换两态再匹配。若两态与另一组的重叠都很低，还须检查是否有态离开了所跟踪的两态空间。最终能量验收使用程序返回的 `CAS_FINAL`，不因重叠匹配而自动改变根序。

## 复查 A 组早期路径

下表按原始宏步编号比较 CPU A 与 GPU A。$\Delta E_i$ 取 GPU 减 CPU，重叠取两态各自的绝对值。所有行均为中间值。

| 宏步 | $\Delta E_0$ / Eh | $\Delta E_1$ / Eh | 活性 $\sin\theta_{\max}$ | 基态重叠 | 激发态重叠 |
|---|---:|---:|---:|---:|---:|
| 0 | 7.625e-7 | 4.491e-6 | 5.808e-4 | 0.999999999 | 0.999999923 |
| 1 | 1.183e-6 | 1.821e-6 | 5.136e-4 | 0.999999999 | 0.999999993 |
| 2 | 4.720e-7 | 1.328e-6 | 1.540e-3 | 0.99999993 | 0.99999989 |
| 3 | 2.433e-3 | 2.503e-3 | 0.3747 | 0.998416 | 0.997397 |

第 2 宏步的第 3 微步（均从零编号），CPU 的增广 Hessian 参数 $\lambda$ 仍为 1，GPU 的值从 1 变为 7.4805。该宏步结束时，两端的 $\lambda$ 分别为 1 和 8.7149，轨道更新范数分别为 0.6736 和 0.1048。下一次求值时两个能量差同时增大到毫 Hartree 量级，电子态仍以同序匹配为优。这定位了轨迹明显分开的步骤。A 组同时存在 RHF 初态、白化与后端运算差异，尚不能单独归因。

## 复算

在仓库根目录用下列命令生成四组新的 RHF 输入并导出轨道。`CUDA_BUILD` 指向完成构建的 CUDA 目录，`study` 是新的实验目录，均用绝对路径。沿用[谱白化实验的环境](../../metric_spectral.md#复算)。实际运行复用了上述两份常规轨道。若复用原 CPU 数据，可在生成输入后用 `python3 -B "$cas/rhf_orbitals.py" --restore "$archive/ta-cpu-1" "$study/rhf/cpu-fp64"` 替代对应计算。

```bash
set -e
cas=$PWD/tools/gpu/research/casscf
mkdir -p "$study"
bash "$cas/../build.sh" "$CUDA_BUILD" "$study/capture" rhf_capture
python3 -B "$cas/rhf_orbitals.py" --inputs "$study/rhf"
for label in cpu-fp64 cpu-high gpu-fp64 gpu-high; do
    (
        cd "$study/rhf"
        mkdir "$label-run"
        cd "$label-run"
        taskset -c 0-7 "$study/capture/rhf_capture" "../$label.json" >"../$label.log" 2>&1
        grep 'RHF_RESULT' "../$label.log"
        mv rhf.bin "../$label.bin"
    )
done
touch "$study/rhf/cpu-high.ready" "$study/rhf/gpu-high.ready"
```

运行 [ABCD 队列](README.md)后可用 CPU A 快照中的 `overlap.bin` 作为共同的 `rhf/overlap.bin`。原实验使用先前导出的同一矩阵，分析时要求每个快照目录内的矩阵与之逐元素相同。在有 NumPy 的工作站上复查时，只需下载四份 RHF 输入、日志、轨道、AO 重叠矩阵及各组的 `run.log` 和 `snapshots`。原始实验目录为 `/home/cbwang/bagel-opt-gpu/abcd-1220`。分析程序不会调用 BAGEL。

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
abc=tools/gpu/research/casscf/abcd
python3 -B "$abc/test_overlap.py"
python3 -B "$abc/overlap.py" "$study" --rhf-only > rhf_check.json
python3 -B "$abc/overlap.py" "$study" > states.json
```
