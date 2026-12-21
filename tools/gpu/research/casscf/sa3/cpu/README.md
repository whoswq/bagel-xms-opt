# TPE 三态等权 SA3-CAS(10,10) 的 CPU 参考

这项独立研究从同一组 RHF 轨道出发，比较 CPU 主段和后续精修的收敛结果。两段的能量分别取自 [reference.json](reference.json) 中的 `initial_casscf.energies_Eh` 和 `casscf.energies_Eh`，都在轨道收敛时读取 `CAS_FINAL`。各态与两两能隙对门限变化的响应远大于平均能量的变化。[现行单卡基准](../../stable/README.md)单独规定输入和验收方法。

| 物理量或计数 | CPU 主段 | CPU 精修 |
|---|---:|---:|
| 轨道门限 / CI 输入门限 | 1e−8 / 1e−8 | 5e−12 / 1e−13 |
| 轨道梯度 RMS | 9.1685e−9 | 1.8770e−12 |
| CI 最大残差 RMS | 3.5913e−10 | 8.8832e−14 |
| 宏步 / 微步 | 53 / 503 | 5 / 44 |
| 独立作业墙钟时间 / s | 1220.57 | 199.10 |
| $E_0$ / Eh | −996.4032682704051 | −996.4032683411015 |
| $E_1$ / Eh | −996.1891775254493 | −996.1891774513819 |
| $E_2$ / Eh | −996.1884101139268 | −996.1884101175871 |
| $E_1-E_0$ / Eh | 0.2140907449557972 | 0.2140908897196141 |
| $E_2-E_0$ / Eh | 0.2148581564782717 | 0.2148582235143977 |
| $E_2-E_1$ / Eh | 0.0007674115224745 | 0.0007673337947836 |

两段的三态平均能量仅相差 $9.64\times10^{-11}$ Eh，单态和能隙却分别相差最多 $7.41\times10^{-8}$ 和 $1.45\times10^{-7}$ Eh。精修对照需使用同一套更严格的收敛门限。表中时间均为单次测量，含各自的 DF 准备和快照写出。

## 参考的来源

- 沿用 [CPU D 高精度 RHF](../../abcd/results.json) 的补偿 DF、CPU 谱分解和 778 列 MO。原始记录中 RHF 迭代 23 步，总能量为 −996.30033638090026 Eh，残差 $8.400\times10^{-11}$，阈值 $10^{-10}$。
- [分子与物理设置](../gpu/expanded/input.json)使用 aug-cc-pVDZ 和 aug-cc-pVDZ-JKFIT。两段 CPU 求解各自重建二中心矩阵、三中心积分和白化结果，复算时核对 CPU D 初始轨道、积分维度、白化方法和保留秩。辅助基组共 2876 个函数，保留秩 2874。
- 主段将以 1 为起点的 80、83、86、87、88、104、109、111、112、113 号 RHF 轨道放到第 84 至 93 列。其余 83 个双占据轨道、685 个虚轨道各保持原序。检查包括完整 778 列的字节顺序及单重态 CSF 表的哈希。
- 精修从主段半正则化后的完整 `final.bin` 重启。此时活性列已连续，直接选第 84 至 93 列。重新求解三态 CI 和轨道，优化器历史重新初始化。主段与精修的时间分列，两者均不含 RHF。

第一次精修指定轨道门限 $10^{-12}$、CI 门限 $10^{-13}$。第 4 至 10 步，轨道梯度 RMS 在 $1.73\times10^{-12}$ 至 $2.19\times10^{-12}$ 之间波动。第 6 步优化器因连续两步进展不足禁用 Schur，随后梯度仍未达标。该试验手动停止，[停滞记录](stalled.txt)仅供诊断，未产生 `CAS_FINAL`。第二次精修从同一主段终态独立开始，仅将轨道门限改为 $5\times10^{-12}$。

## 同一起点附近的态混合

在 $10^{-8}$ 的轨道梯度门限下，CPU 主段与旧 GPU 的 RHF、逐态能量和能隙的最大绝对误差依次为 $5.46\times10^{-12}$、$4.18\times10^{-11}$ 和 $2.10\times10^{-11}$ Eh，7 项全部通过，`failed=0`、`abs_fallback=0`。这个结论仅适用于主段阈值。

按原实验提示线统计，52 个尚未收敛的宏步中，9 步至少一项态能量超出提示线，52 步至少一项能隙超出提示线。两者最大偏差均出现在第 13 步，分别为 $1.12\times10^{-4}$ 和 $2.18\times10^{-4}$ Eh。此时两个激发态的同态重叠约 0.939，交叉重叠约 0.343，两态子空间重叠矩阵的最小奇异值为 0.999887。收敛后原坐标系下三个同态重叠均高于 0.9999999999，支持近简并区发生短暂态混合的解释。

## 重现与复核

集群根目录为 `$BAGEL_WORK`，主段与第二次精修原始日志及快照位于其下的 `stable-tpe-cpu-1220-5X9oBR/{run,refine5}`，首次停滞试验在同级的 `refine` 目录。复现使用 `abcd-1220/rhf/cpu-high.*`、`cas-all-1219/tables/cas10-10.bgcsf` 以及 [三态诊断器](../gpu/build.sh) 的 `cpu` 模式。以下命令使用已构建的驱动，CPU 物理核 0 至 7，GPU 不可见。

```bash
root=$BAGEL_WORK
here=$root/source/tools/gpu/research/casscf/sa3/cpu
exe=$root/sa3-1220/cpu/build/measure
source "$HOME/intel/oneapi/setvars.sh" >/dev/null
export LD_LIBRARY_PATH="$root/deps/usr/lib64:$root/deps/cu129/lib:$LD_LIBRARY_PATH"
out=$(mktemp -d "$root/tpe-cpu-XXXXXX")
taskset -c 0-7 bash "$here/run.sh" "$root" "$exe" "$out/run"
taskset -c 0-7 bash "$here/run.sh" "$root" "$exe" "$out/refine5" "$out/run"
python3 -B "$here/reference.py" "$root" --run "$out/refine5" --previous "$out/run" \
    --csv "$out/trajectory.csv" >"$out/reference.json"
```

若仅复核原始结果，可将 `out` 指向存档目录，另选新的输出路径。`python3 -B "$here/reference.py" "$root" --input --previous "$out/run" --refine-tol 1e-12` 可还原第一次精修的输入。精修输入含主段文件的绝对路径，迁移目录后重新生成的输入哈希会改变。[逐宏步记录](trajectory.csv)按各段从 0 开始编号。

针对[旧 GPU 独立计算](../gpu/expanded/results.json)的诊断只与相同阈值下的 CPU 主段配对。`baseline.py` 读取双方快照和 `stability-1220/H.bin`，用 NumPy、SciPy 计算多电子态重叠。[逐项差值](comparison.json)为 GPU 减 CPU，脚本在任一最终项超限时返回 1，中间偏差只统计提示。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    "$root/gpu4study/py/bin/python" -B "$here/baseline.py" "$root" "$out/run" >"$out/comparison.json"
```
