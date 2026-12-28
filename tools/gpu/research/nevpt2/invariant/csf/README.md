# 多态共同 Dyall 二阶原型

**研究快照，待进一步研究和优化。** 本版用于复现实验，结果尚未纳入正式基准。

后续工作包括核查四苯乙烯的参考能重建偏差，补齐未冻结双占轨道的波函数输运和通用解析核导数，并降低大活性空间下 Hamiltonian 作用的显存占用和运行时间。目前已测八例二阶能量、水和富烯的数值梯度，以及水的数值导数耦合。

本目录处理实数、等权、单重态、单进程的原生 CSF 参考。默认使用 `balanced` Krylov 深度、η = 10⁻⁶ 和 s = 100。只计算二阶有效 Hamiltonian。生产 [SC-NEVPT2](../../../../../../docs/gpu/nevpt2/FLOW.md) 仍按根使用强收缩。两者的零级算子、收缩方式和输出范围不同。

## 构建和复现

从仓库根目录启动，沿用 [GPU 环境和 CSF 表](../../../../../../docs/gpu/DEVELOPMENT.md)。需要与 CUDA BAGEL 构建匹配的 MPI、编译器及运行库，Python 需要 NumPy、SciPy 和 CuPy。让 `cuda_build` 指向已配置的构建目录，`tables` 指向标准 BGCSF01 表目录，`lock` 指向该物理卡的作业锁。XMS 对照需要启用 SMITH。每次计算使用新输出目录。

```bash
src=tools/gpu/research/nevpt2/invariant/csf
mod=tools.gpu.research.nevpt2.invariant.csf
work=$(mktemp -d)
bash "$src/build.sh" "$cuda_build" "$work"
export BAGEL_GUGA_LIBRARY="$work/graph.so" BAGEL_CSF_TABLES="$tables"
python3 -B -m unittest discover -s "$src" -t .
CUDA_VISIBLE_DEVICES=0 BAGEL_TEST_CUDA=1 flock "$lock" python3 -B -m unittest discover -s "$src" -t .
CUDA_VISIBLE_DEVICES=0 flock "$lock" python3 -B "$src/test_integrals.py" --cuda
flock "$lock" python3 -B -m "$mod.bench" watertz "$work" "$work/water" --tables "$tables" --device 0 --xms
```

[bench.py](bench.py) 从 [常规清单](../../../../../../examples/gpu/PARAMETERS.md) 获取几何、态数、活性空间、冻结数和精度设置。可换用清单中其余常规体系。模块使用四个主机线程，在外部设置亲和性和作业内存上限。每次只暴露一张卡。大型 XMS 作业可能超出单机主存。去掉 `--xms` 可独立运行二阶原型。

- `center/ref` 中的 `roots.bin` 保存最终能量、MO 系数和 CSF 列。单独运行 [prepare.py](prepare.py) 时需要工作目录中的标准四块 `input.json`。可选的 `ref.archive` 仅供 SMITH 对照。
- `center/calc/post.json` 记录有效矩阵、各扇区、参考态偏差和耗时。用 `python3 -B -m "$mod.run" "$work/native.so" "$work/water/center/ref" --frozen 1 --device cpu` 在另一空目录复核水的后处理，需在 PYTHONPATH 中保留源码根目录。其他体系按清单使用对应的冻核数。
- `post_s` 从 AO 因子白化、MO 变换开始，到二阶结果同步为止。`xms/run.log` 的 `XMS_POST_SECONDS` 覆盖 SMITH 构造、求解和析构。均排除共用参考态的制备、读档及 AO 积分生成。各阶段的 `exit.json` 另存进程墙钟。核查 `CASPT2_STATE` 的 `gpu_steps` 和 `post.json` 的 `profile`，GPU 启动不保证每一步都在设备上。
- `--derivative gradient` 对各笛卡尔分量独立重算正负位移的参考态和二阶能量，取 S₁ 中心差分。对于全部双占轨道冻结的参考，`--derivative both` 还计算 S₀/S₁ 导数耦合。默认步长为 0.0002 bohr，可用 `--step 0.0001` 复核。输出为 `derivatives.json`，分量按原子顺序及 xyz 排列，单位分别为 Eh/bohr 和 bohr⁻¹。计算需要 6N 个位移点，保留各点波函数会额外占用磁盘。XMS 的解析联合导数另用标准驱动请求 `energy gradient nac`。

## 表示和检查

[graph.cc](graph.cc) 复用生产 GUGA 路径模板，按空间占据限制外部槽。活性区最多 12 个轨道，含槽最多 14 个站点。二阶程序从 `fci()->csf_roots()` 直接取列，不构造或读取行列式振幅。BAGEL 原有 CASSCF 求解器及其旧接口内部仍有 Dvec 的压缩和展开。设备端保留有序生成元，只有实际两对积分在舍入误差内分别对称时才合并等价列。[sigma.py](sigma.py) 依据显存与矩阵尺寸分片，分配失败缩小面板。[integrals.py](integrals.py) 选择完整 Gram、含活性轨道对的子块或 DF 分片。[共享 DF 模块](../../../common/df.py)构造 Fock 矩阵，分块处理闭壳双激发。Dyall 外部轨道旋转和流参数由本方法确定。

[solver.py](solver.py) 在每个外部扇区保留一个自由空间指标。不同轨道位移的矩与活性 Hamiltonian 的中心矩卷积。投影条件检查失败时先在主机核验，再在空间允许时显式增广 QR。固定深度的计算没有迭代到某一二阶能量门限的含义。比较不同方法时按能量排序报告，根的物理特征需另行跟踪。

[response.py](response.py) 提供固定表示下的方向导数。[wave.py](wave.py) 恢复有序振幅，投影物理双槽，用完整波函数 Gram 的正逆平方根正交化。[transport.py](transport.py) 用跨几何 AO 重叠取活性和虚轨道块的正交因子，保留两空间间的一阶联络。相邻态先对齐符号，再对重叠导数取反对称部分。这个局部展开只用于中心差分。小能隙、根重叠不足或失去正交性会中断计算。含未冻结双占轨道的完整波函数输运和一般分子的解析轨道、CI 响应尚未接入。
