# active_guess 功能验证

本目录检验[初猜模块](../../src/wfn/active_guess/)的输入、输出和选轨结果。使用方法见[输入示例](../../examples/active_guess/README.md)。CPU 与 GPU 的独立收敛、能量对照及计时统一见[单卡基准](../../docs/gpu/BENCHMARK.md)。

## 检查输入与导出

在仓库根目录执行命令。将 `build` 设为已编译的 BAGEL 构建目录，并加载对应的运行环境。

```bash
check=tools/active_guess
python3 -B "$check/test_inputs.py" "$build/src/BAGEL"
```

[输入测试](test_inputs.py)仅使用 Python 标准库，检查目标解析、自动补入、带电体系的电荷传递、CASSCF 空间一致性、Molden 导出和参考波函数的保存与重读。Zn 原子的测试覆盖两套工作基 d 收缩的投影权重、方向选择和简并截断。Ar 原子的测试覆盖 MINAO 与工作基组合、占据和虚轨道候选不足。脚本还检查 RHF 未收敛、指定的方向线性相关及输入冲突等错误。测试在临时目录运行，CPU 和 CUDA 构建均可执行，输入均使用 CPU 路径。

## 固定 RHF 输入的数值验收

[测试程序](fixed.cc)链接已编译的 BAGEL 共享库，导出 RHF 轨道、Fock 矩阵、目标重叠、旋转矩阵和旋转后的轨道。[独立校验脚本](compare_fixed.py)使用 PySCF 的 MINAO 积分以及 NumPy 和 SciPy，在同一份 RHF 输入上重建选轨结果。这些 Python 依赖只用于测试。

```bash
work=$(mktemp -d)
bash "$check/build_fixed.sh" "$build" "$work/fixed"
python3 -B "$check/compare_fixed.py" "$work/replay" --exe "$work/fixed" > "$work/checks.json"
```

指定 `--exe` 时脚本新建输出目录，保留各例输入、日志和矩阵。省略此参数可直接复核已有目录。若有萘的 aug-cc-pVTZ 参考文件，可追加 `--archive /path/to/reference`。该目录须包含来自同一计算的原始 `initial.bin` 和 PySCF 的 `avas.bin`。导出程序读取初始轨道时检查矩阵大小，校验脚本检查 AVAS 矩阵大小并比较占据和虚轨道的活性子空间。该参考没有 Fock 能量，仅当两个空间中的 AVAS 候选数都恰好等于所需轨道数时才能使用。

比较占据和虚轨道子空间时，分别检查投影矩阵与主角余弦，消除轨道符号和等价旋转的影响。脚本还检查目标重叠、旋转正交性、完整系数、密度及活性轨道正交性。对每个矩阵使用完整 Frobenius 范数，对向量使用欧氏范数，判据为

$$ \lVert A-B\rVert \leq \max\!\left(10^{-12},\,10^{-12}\max(\lVert A\rVert,\lVert B\rVert)\right). $$

弥散基组下，原始 RHF 虚轨道可能已偏离正交。令 $S=LL^T$，程序以 $X=L^T C$ 计算重叠，并以 $U$ 表示选轨得到的分块旋转。比较 $X_{\mathrm{out}}^T X_{\mathrm{out}}$ 和 $U^T X_{\mathrm{in}}^T X_{\mathrm{in}}U$ 可检查旋转是否保持完整输入度量。报告另列旋转前后相对于单位矩阵的偏差。每项均记录 `failed` 和 `abs_fallback`，前者必须为零，后者只统计仅靠绝对容差通过的项。
