# 乙烯的锥形交叉与刚性扭转

**[cc-pVDZ 的独立计算与坐标](ccpvdz/README.md)** 使用下述同一几何切面。在 CAS(4,3) 上，XMS 和三阶的交点相差 5.04°，在对方结构上的能隙为 0.319 和 0.302 eV。[两套 MR-CISD 参照](ccpvdz/mrci/README.md)都在 84.00° 和 84.92° 之间观测到能序反转。下文的 FCI 精度评价仅限 STO-3G。

[FCI 坐标](ci/fci.xyz) · [二阶坐标](ci/balanced43.xyz) · [三阶坐标](ci/cubic43.xyz) · [XMS 坐标](ci/xms43.xyz) · [交点对照表](ci/summary.csv) · [刚性扭转逐点数据](points.csv) · [论文](../../../../../../papers/spin-scalar-dyall/README.md)

先用全电子 FCI 找到一个扭转并单端锥化的 $S_0/S_1$ 交点，再在同一构型比较二阶、三阶 Dyall 与 XMS-CASPT2。三种方法各自寻根后，再用 FCI 计算各自预测构型上的能隙。以下 FCI 结果限于 STO-3G、cc-pVDZ-JKFIT 密度拟合、16 电子和 14 个空间轨道。$M_S=0$ 有 9,018,009 个行列式。没有冻结碳 1s。

## 全电子 FCI 交点

[构型定义](seam.py)取自 [Mori 与 Martínez 的补充材料表 S2](https://s3-eu-west-1.amazonaws.com/pstorage-acs-6854636/4087474/ct300892t_si_001.pdf#page=5)的锥化构型，施加镜面对称。碳位于 $(0,0,\pm a)$，两只固定氢在 $xz$ 面内，另两只氢的坐标为

$$
R_z(\tau)(L\sin\alpha,\pm v,a+L\cos\alpha)^T .
$$

$a=0.7129555992$、$L=0.8466167019$、$v=0.7691090486$，长度用 Å。$\alpha$ 为正 $z$ 端 H–C–H 角平分线与向外 C–C 轴的夹角，数据中写作 `theta_deg`。$\tau$ 为绕轴附加转角，数据中写作 `twist_deg`。$\tau=0$ 时两条 H–H 向量正交，镜面反射交换上端两个氢。该端 H–C–H 夹角固定在 84.51°，C–C 固定在 1.42591 Å。这个切面形变较大，未沿完整交叉缝最小化能量。

[寻根记录](ci/crossing.json)以 101° 的三重态 ROHF 轨道定义正交基，在移动 AO 基中使用 $S(q)^{-1/2}S(q_0)^{1/2}C(q_0)$。单重态试向量从开壳层和两个闭壳层组态构造。对每个构型用块 Davidson 求解，随后在两根张成的空间中对角化反射算符，以有符号能差 $E_{A'}-E_{A''}$ 在 104.93° 和 105.25° 间求零点。镜面上的记录按奇、偶次序保存两根，`gap_Eh` 始终取绝对值。

- 交点在 $\alpha=104.943245728°$、$\tau=0°$，总能为 $-76.971759234\,E_h$。未舍入几何的数值劈裂为 $1.65\times10^{-12}\,E_h$，独立重施哈密顿量后较大的残差为 $2.77\times10^{-10}\,E_h$ 以下。劈裂只反映寻根停止精度。
- [三根求解](ci/three_roots.json)给出第三单重态比低能对高 $0.19311043\,E_h$。[独立复算](ci/random.json)使用 BAGEL 轨道、4096 个低对角元上的随机初猜和 PySCF 自带 Davidson。三根能量、三个能隙的最大差分别为 $1.65\times10^{-11}$ 和 $1.74\times10^{-12}\,E_h$ 以下。简并处比较态对投影，避免单根旋转的不定性。
- 对积分作 0.001 和 0.0005 rad 的双边差分，再以交点处的两根投影哈密顿量导数并外推。$(H_{ee}-H_{oo},2H_{oe})$ 对 $(\alpha,\tau)$ 的雅可比矩阵两列线性独立，完整能隙开口斜率为 0.18132 和 0.20652 $E_h$/rad。非对角元绝对值小于 $4\times10^{-12}$，符号依赖相位。[直接位移复算](ci/controls_rays.json)给出锥化角偏移 −0.1°、+0.1° 和扭转角偏移 +0.1° 时的能隙 0.31643、0.31650 和 0.36045 mEh。

## 三种方法在同一切面上的表现

使用等权三单重态 SA-CASSCF，同一点同一模型的三种微扰结果读取同一份 BAGEL 归档。XMS 用 SS-SR 内收缩、0.2 $E_h$ 虚移。二阶与三阶使用相同的[自旋标量 Krylov 投影](../cubic/README.md)，固定 $s=100\,E_h^{-2}$、$\eta=10^{-6}$ 和各类别深度。未根据交点调参。[中心点](ci/center43.json)的 CAS(4,3) 二阶能隙为 5.07506 mEh，三阶为 0.21008 mEh，去掉收缩后为 0.21020 mEh。主变化来自三阶项。

| 参考和方法 | 在 FCI 交点的能隙 / mEh | 预测角度 / ° | 角度偏差 / ° | 在预测点的 FCI 能隙 / mEh | 在 FCI 交点的两态平均能量偏差 / mEh |
|---|---:|---:|---:|---:|---:|
| (4,3) [二阶](ci/balanced43.xyz) | 5.075 | 103.53267 | −1.41058 | 4.455 | +35.045 |
| (4,3) [三阶](ci/cubic43.xyz) | 0.210 | 105.00833 | +0.06508 | 0.206 | +18.550 |
| (4,3) [XMS](ci/xms43.xyz) | 4.406 | 106.19403 | +1.25078 | 3.964 | +26.633 |
| (2,2) [二阶](ci/balanced22.xyz) | 39.488 | 93.90089 | −11.04236 | 34.127 | +41.574 |
| (2,2) [三阶](ci/cubic22.xyz) | 9.108 | 102.56287 | −2.38038 | 7.507 | +22.060 |
| (2,2) [XMS](ci/xms22.xyz) | 25.715 | 97.85301 | −7.09023 | 22.142 | +23.829 |

两套活性空间均以三阶的角度偏差绝对值和反算能隙最小，XMS 次之。纯二阶在这个基组下偏差最大。扩大到 (4,3) 后三种方法的交点都更接近 FCI。表中的二阶在记录中记作 `balanced`。

[FCI 与三根参考的重叠](ci/projections.json)含全部双占轨道。两目标态任意归一线性组合在 CAS(2,2) 和 CAS(4,3) 三根中的最小投影权重分别为 0.776 和 0.852。[CAS(4,3)](ci/line43.json) 与 [CAS(2,2)](ci/line22.json) 的角度搜索从 FCI 交点开始，以能隙平方的中心差分估计有序能隙导数，沿镜面对称线求零点。六个零点的剩余能隙均低于 $4.0\times10^{-10}\,E_h$。在各自的零点用 0.02°、0.01° 的轴向与混合位移计算能隙平方 Hessian 的一半，得到正定的 $J^TJ$ 估计。以上斜率来自角度切面，尚未比较完整核坐标的分支平面主角度。反向 FCI 对照见 [CAS(4,3)](ci/controls_43.json) 和 [CAS(2,2)](ci/controls_22.json)。

[交点附近的等距七点](ci/grid.csv)固定 $\tau=0$，在 FCI 交点两侧各取三个点，步长 0.5°。CAS(4,3) 二阶、三阶、XMS 的能隙 MAE 为 4.200、0.212、3.701 mEh。三阶在七点均更接近 FCI。CAS(2,2) 的三项为 36.801、6.866、23.053 mEh。图中的额外点用于标记交点和核验斜率，不计入七点平均。

![全电子 FCI 构型和 CAS(4,3) 在共同几何上的能隙，右图放大 FCI 交点附近](../../../../../../papers/spin-scalar-dyall/figures/intersection.png)

[交点与局部扫描验收](ci/checks.json)覆盖 CAS(4,3) 的 80 组和 CAS(2,2) 的 86 组计算。两套参考的活性轨道和三根参考相对交点的最小重叠奇异值分别为 0.99931 和 0.93428。XMS 整程和归档重启的 498 个态能和 498 个能隙的最大差分别低于 $2.39\times10^{-11}$ 和 $1.29\times10^{-11}\,E_h$，failed 和 abs_fallback 均为零。最大 XMS、轨道和活性空间 CI 残差分别低于 $8.85\times10^{-11}$、$8.78\times10^{-11}$、$7.48\times10^{-15}$。

## 刚性扭转单独计分

[七点数据](full.json)固定 C–C 为 1.338 Å，C–H 为 1.086 Å，C–C–H 为 121.7°，每隔 15° 取一点。此处的扭转角从平面开始。正交的两个 CH₂ 仍有 [4.864 eV 的单重态能隙](orthogonal.json)，最低三重态仅高 0.281 eV。局域化后 $S_0$ 的两个碳各占一个电子的权重为 89.8%，$S_1$ 两电子同占一端的权重为 86.9%。保持键长，额外将一端倾转 60°，[FCI 能隙](pyramid.json)降为 3.901 eV。

[平面态对称性](labels.json)显示 CAS(2,2) 漏了 $B_{1g}$ 的 $S_1$。15° 的两态最小覆盖只有 0.479。余下五点二阶、三阶、XMS 能隙 MAE 为 3.786、2.135、3.311 mEh。事后扩大到 CAS(4,3)，七点均覆盖最低态对。三阶的两个态能逐点更准，XMS 在五个能隙上更准，[二阶、三阶、XMS 能隙 MAE](metrics.csv) 为 3.781、2.850、1.976 mEh。CAS(4,4) 出现选轨跳变，只保留诊断。见[归档、轨道与态跟踪](REFERENCE.md)。

- [数值验收](checks.json)覆盖 28 个 FCI 根。最大真残差 $3.83\times10^{-10}\,E_h$，最大自旋平方 $1.89\times10^{-19}$ 以下。0°、75° 的随机初猜独立求解均通过。刚性 90° 的 CAS(2,2) XMS 归档重启与整程复算有 3 个态能和 3 个能隙超限，最大差 1.167 μEh。[从 RHF 另起计算](REFERENCE.md#归档和程序复核)的最大能隙差为 1.199 μEh。表中仍列归档值。
- [冻结碳 1s 的初猜](valence.json)仅用于起步。90° 第四、五根近简并，截取四根的子空间检查失败，最低三根通过。[15° 首次求解](first_attempt.json)单次正交化未收敛，生产结果统一用两次正交化。七点各 22–29 步，81–91 次哈密顿量作用，墙时 59–117 秒，进程峰值约 5.4 GiB。CPU 线程数和并发负载有变化。
- [稀疏与稠密三阶核](sparse.json)对 21 组参考的态能、能隙和矩阵分别检查 63 项，均无失败或绝对值回退。单线程复用索引时，CAS(4,3) 七点三阶计算三次的中位数为 0.259 秒，稠密版 2.995 秒，稀疏索引另需 0.170 秒。计时从分子轨道积分开始，不含参考优化。

## 复算

从上一级 `invariant/` 运行，使用 Python、PySCF 2.15.1、NumPy 1.26.4、SciPy 1.11.4。各实验采用独立的新目录。只核对现有数据和重建表格时仅需 NumPy。刚性扫描的 `validate.py` 写完表格后会因上述 XMS 差异返回非零状态。

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
check=$(mktemp -d)
python -B torsion/ci_report.py "$check/ci"
python -B torsion/validate.py "$check/rigid"
```

### 重新找交点并交叉验证

参考[构建说明](REFERENCE.md)加载 BAGEL CPU 环境，将 `work` 指向含 BAGEL、overlap 的构建目录。第一步 FCI 单独运行，不依赖 BAGEL。复算时为独立的 PySCF 求解器用 090 标记 H–H 向量正交的构型，使用新的 `random` 子目录以区别刚性扫描。

```sh
base=$(mktemp -d)
out="$base/jobs"
pub="$base/results"
OMP_NUM_THREADS=10 OPENBLAS_NUM_THREADS=3 python -B torsion/seam.py "$out" "$pub"
bash xms/intersections/probe.sh "$work" "$base"
for m in 22 43; do
  extra=()
  if [ "$m" = 43 ]; then extra=(--other-ref "$out/center22"); fi
  python -B torsion/compare_ci.py --build "$work" --probe "$base/probe" \
    --xyz "$pub/fci.xyz" --work "$out/center$m" --model "$m" \
    --output "$pub/center$m.json" "${extra[@]}"
  python -B torsion/method_seams.py --build "$work" --probe "$base/probe" \
    --work "$out" --data "$pub" --model "$m"
done
python -B torsion/ci_projection.py "$out" "$pub/projections.json"
for mode in rays 43 22 grid; do
  OMP_NUM_THREADS=9 OPENBLAS_NUM_THREADS=3 python -B torsion/ci_controls.py "$out" "$pub" "$mode"
done
mkdir -p "$out/random/090"
cp "$out/center22/input.npz" "$out/random/090/"
OMP_NUM_THREADS=10 OPENBLAS_NUM_THREADS=2 python -B torsion/all_electron.py "$out/random" "$out/check" 90
cp "$out/check/090/fci.json" "$pub/random.json"
python -B torsion/ci_report.py --source "$pub" "$pub"
```

### 从归档重算刚性扭转

[输入包](inputs.tar.gz)含 21 组参考及另一个倾转构型的积分和轨道数据。BAGEL 重建见 [REFERENCE.md](REFERENCE.md)。冻结轨道的初猜脚本返回非零状态时先检查 `first_three_failed_angles` 为空且只有 90° 的第四根子空间失败，再继续。

```sh
out=$(mktemp -d)
tar -xzf torsion/inputs.tar.gz -C "$out"
cp torsion/reference.json torsion/expansion.json "$out/"
OMP_NUM_THREADS=2 python -B -m torsion.valence "$out" --output "$out/valence.json"
OMP_NUM_THREADS=10 OPENBLAS_NUM_THREADS=3 python -B torsion/block.py "$out/refs" "$out/val" "$out/full" 0 15 30 45 60 75 90 --keep
OMP_NUM_THREADS=11 python -B torsion/all_electron.py "$out/refs" "$out/jobs" 0 75 --keep
python -B -m torsion.labels "$out" --output "$out/labels.json"
OPENBLAS_NUM_THREADS=3 python -B torsion/analyze.py "$out" "$out/full.json"
OMP_NUM_THREADS=12 python -B torsion/orthogonal.py "$out" "$out/orthogonal.json"
OMP_NUM_THREADS=5 python -B -c 'from torsion.valence import solve; from pathlib import Path; import sys; solve(Path(sys.argv[1]),90)' "$out/tilt"
OMP_NUM_THREADS=10 OPENBLAS_NUM_THREADS=4 python -B torsion/block.py "$out/tilt/refs" "$out/tilt/val" "$out/tilt/full" 90 --keep
python -B torsion/pyramid.py "$out/tilt" --collect "$out/pyramid.json"
c++ -std=c++14 -O3 -fPIC -shared cubic/sparse.cc -o "$out/sparse.so"
python -B torsion/sparse_scan.py "$out" "$out/sparse.so" "$out/sparse.json"
python -B torsion/validate.py --source "$out" "$out/tables"
```
