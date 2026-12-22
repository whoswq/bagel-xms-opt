# 乙烯的两个低能单重态在 cc-pVDZ 下在哪里相交

[六个交点与开口斜率](summary.csv) · [逐点能隙](cut.csv) · [双向比较与数值核验](comparison.json) · [STO-3G 全 CI 基准](../README.md)

在等权 SA3-CAS(4,3) 下，XMS-CASPT2 与三阶 Dyall 的交点沿锥化角相差 **5.04°**。六个原子按相同编号做平移和正旋转，等权 RMSD 为 **0.0324 Å**。在对方的交点上计算，能隙分别为 **0.319 和 0.302 eV**。因此两种方法给出的结构在几何上接近，对最低两态是否简并的预测却有明显差异。[另用全电子 MR-CISD 计算这三个候选交点](mrci/README.md)后，共同轨道及逐态优化两套参照都倾向于两个 Dyall 交点。二阶、三阶彼此的次序随参照改变。未得到 cc-pVDZ 全 CI 极限。

## 相同构型上的直接比较

[几何定义](../README.md#全电子-fci-交点)固定 C–C 为 1.42591 Å，一端 H–C–H 为 84.51°。$\alpha$ 是该端 H–C–H 角平分线与向外 C–C 轴的夹角。表中每个交点的附加扭转角 $\tau$ 都是零，两端 H–H 向量互相垂直。角度栏**不表示乙烯的扭转角**。这是扭转和单端锥化构成的受限二维切面，尚未沿交叉缝优化最低能量交点。

| 参考 | 确定结构的方法 | $\alpha$ / ° | XMS 能隙 / eV | 二阶能隙 / eV | 三阶能隙 / eV | 相对 XMS 结构 RMSD / Å |
|---|---|---:|---:|---:|---:|---:|
| (4,3) | [XMS](xms43.xyz) | 88.86153 | 0 | 0.25605 | 0.30236 | 0 |
| (4,3) | [二阶](second43.xyz) | 84.91891 | 0.25062 | 0 | 0.06513 | 0.02539 |
| (4,3) | [三阶](cubic43.xyz) | 83.82195 | 0.31926 | 0.07010 | 0 | 0.03239 |
| (2,2) | [XMS](xms22.xyz) | 76.82640 | 0 | 0.18210 | 0.41411 | 0 |
| (2,2) | [二阶](second22.xyz) | 73.75389 | 0.17541 | 0 | 0.59069 | 0.01885 |
| (2,2) | [三阶](cubic22.xyz) | 83.69200 | 0.40436 | 0.60075 | 0 | 0.04305 |

零表示用未舍入的结构求得的剩余能隙低于 $4.2\times10^{-11}\,E_h$。表中的差值均为 $E_1-E_0$。二阶指自旋标量 Krylov 收缩的共同 Dyall 微扰。三阶在同一计算中加上[外部空间相互作用](../../cubic/README.md)。二者使用相同的固定收缩深度、$s=100\,E_h^{-2}$ 和 $\eta=10^{-6}$。两种近似分开列出，三阶的结果不能归在 NEVPT2 名下。

![等权三态参考下的乙烯能隙随锥化角的变化](gaps.png)

空心符号标出采样点，实心符号标出各自的零点。细竖线表示另一个方法在此处算出的能隙。连线只用于引导视线，两图坐标范围不同。图中每个整数角度和三个零点均直接计算了全部三种方法。

## 交点、参考态和数值检查

- 每个几何和模型只用一份 SA-CASSCF 归档。16 电子、48 个球谐空间轨道，cc-pVDZ-JKFIT 拟合，碳 1s 也参与相关。BAGEL XMS 默认对照采用 SS-SR 和 $0.2\,E_h$ 虚移。另以相同初猜从头运行 CASSCF 和 XMS 核对归档重启结果。
- 在 $\tau=0$ 上用能隙平方的三点局部抛物线估算极小值，再直接求能量。用 0.02° 和 0.01° 的轴向及混合位移估算 $\tfrac12\nabla^2(E_1-E_0)^2$，两个步长在六个交点都给出正定矩阵。两次估计的 Frobenius 差最大为 $2.21\times10^{-7}\,E_h^2/\mathrm{rad}^2$ 以下。CAS(4,3) 的完整能隙沿 $(\alpha,\tau)$ 开口斜率为 XMS (0.13534, 0.15754)、二阶 (0.13506, 0.16566)、三阶 (0.12461, 0.17769)，单位 $E_h$/rad。它们只描述这两个角坐标，未比较全维分支平面的主角度。
- 每套参考均从[同一初始构型](../ci/fci.xyz)重做 cc-pVDZ 的 RHF 和 SA3。按 1 起算，初始活性轨道分别取 7–9 与 8–9。各位移从该套参考投影并重新优化，检查活性轨道及含双占轨道的三态重叠。沿途最小奇异值分别为 0.8927 和 0.8166。若在每点从 RHF 独立按序号选轨，[CAS(4,3) 对照](controls43.json)的最小活性轨道重叠从 95° 的 0.9968 降至 90° 的 $1.6\times10^{-10}$。另一次 CAS(2,2) 粗搜索在 69° 的三态重叠为 0.7894，低于预设的 0.8，未参与统计。二阶搜索改从 77° 开始。
- 从 (2,2) 换到 (4,3)，XMS、二阶、三阶的交点分别移动 +12.035°、+11.165°、+0.130°。三阶和 XMS 的相对顺序发生反转。[81° 到 89° 的九个共同构型](pairs.json)中，两套 CASSCF 最低两根重叠矩阵的最小奇异值平方为 0.939。三根重叠矩阵的最小奇异值平方始终低于 $4\times10^{-24}$。参与态平均的第三个方向不匹配，不能把三阶的 0.130° 解读为活性空间已收敛。
- [CAS(4,3)](variants43.json) 在三阶交点处，SS-SR 虚移改成 0 或 $0.1\,E_h$，XMS 能隙为 0.32010 和 0.31998 eV。保留 $0.2\,E_h$ 虚移改用 MS-MR 得 0.31953 eV。固定坐标复算，未对这些变体重新寻根。[CAS(2,2)](variants22.json) 的相应数值为 0.38462、0.38631 和 0.40511 eV。在 XMS 和三阶各自的预测结构上，去掉三阶收缩使能隙最多改变 0.075 meV 和 0.310 meV，分别对应 [(4,3)](controls43.json) 和 [(2,2)](controls22.json)。
- [(4,3) 的 82 点](line43.json)和 [(2,2) 的 86 点](line22.json)中，第三根至少高于第二根 $0.1615\,E_h$。XMS、轨道和 CAS 求解的最大残差分别低于 $6.34\times10^{-11}$、$8.98\times10^{-11}$ 和 $1.57\times10^{-14}$。XMS 整程与重启各核对 504 个态能和 504 个能隙，最大差分别低于 $1.85\times10^{-13}$ 和 $3.56\times10^{-13}\,E_h$。[从空目录重算两个点](repeat.json)另核对 24 个态能和 24 个能隙，最大差 $4.27\times10^{-14}\,E_h$ 以下。两项检查均无超限或绝对门限回退。

## 成本与基准的限制

[同归档、含积分变换的能量计时](../../performance/scaling/README.md)给出三个 CAS(4,3) 候选交点上的单线程结果。纯二阶每次 46.83–47.57 ms，XMS 每次 38.22–38.46 ms。以下三阶程序还需要物理振幅和外部空间相互作用。

初始构型的 [CAS(4,3) 单线程 CPU 记录](controls43.json)含 973,629 个外部行列式。三阶原型从已导出的积分开始，第一次用时 35.15 s，其中建索引 30.75 s，复用索引后 4.29 s，进程峰值 RSS 为 8.16 GiB。主要数组的保守预估为 19.85 GiB，本实验把上限显式设为 21 GiB。XMS 从归档运行的求解器计时为 0.045 s。两段计时的起点不同，均不含参考态优化，原型的单点耗时仍明显较长。全程未使用 GPU。

常规 $M_S=0$ 全 CI 有 $\binom{48}{8}^2=1.424\times10^{17}$ 个行列式，单个稠密双精度向量需要 1.14 EB。即使冻结两个碳 1s，$\binom{46}{6}^2$ 个系数也需 702 TB。另用 [block2](https://block2.readthedocs.io/en/latest/user/basic.html) 0.5.4 在初始构型试算了 16 电子、48 轨道的[两单重态 DMRG](dmrg.json)。六线程共 173 s，最后两个键维数 96 和 128 的能隙从 54.07 变到 51.51 m$E_h$，最后一步截断权重 $4.06\times10^{-4}$。该点不在本次六个零点上，结果未收敛，只用于估计计算量。

## 复算

在 `invariant/` 目录运行。已有记录只需 NumPy，绘图另需 Matplotlib。去掉 `--plot` 可以只复核数值和坐标。

```bash
out=$(mktemp -d)
python -B torsion/dz_report.py torsion/ccpvdz "$out" --plot
for f in summary.csv cut.csv comparison.json; do cmp "$out/$f" "torsion/ccpvdz/$f"; done
```

按[构建说明](../REFERENCE.md)加载 CPU 环境，将 `work` 指向包含 BAGEL 和 overlap 的目录，使用有 PySCF 的 Python。两套扫描都完成后再做跨模型重叠。每次更换程序、基组或参数时使用新的工作目录。相同设置可从已核验的几何记录继续。

```bash
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BAGEL_NUM_THREADS=1
dst=$(mktemp -d)
bash xms/intersections/probe.sh "$work" "$dst"
c++ -std=c++14 -O3 -fPIC -shared cubic/sparse.cc -o "$dst/sparse.so"
args=(--build "$work" --probe "$dst/probe" --library "$dst/sparse.so" --max-mib 21504)
run=(--work "$dst" --data "$dst/summary")
python -B torsion/dz_crossings.py "${args[@]}" "${run[@]}" --model 43 --start 89 85 85
python -B torsion/dz_crossings.py "${args[@]}" "${run[@]}" --model 22 --start 77 81 77
for m in 43 22; do
  python -B torsion/dz_checks.py "${args[@]}" "${run[@]}" --model "$m"
done
python -B torsion/dz_report.py "$dst/summary" "$dst/report"
```

可选的两点复核使用空目录。最后一行的 DMRG 试算需要额外安装 block2。

```bash
repeat_dir=$(mktemp -d)
python -B torsion/dz_points.py "${args[@]}" --work "$repeat_dir" --model 43 83.82195070504
python -B torsion/dz_points.py "${args[@]}" --work "$repeat_dir" --model 22 76.82639816357
python -B torsion/dz_report.py torsion/ccpvdz "$dst/repeat" --repeat "$repeat_dir"
OMP_NUM_THREADS=6 python -B torsion/dmrg_pilot.py "$dst/43/input.npz" "$dst/dmrg43"
```
